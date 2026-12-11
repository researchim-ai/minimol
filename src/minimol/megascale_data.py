"""Input-only reference reconstruction, deduplication and prior-context quarantine."""

import hashlib
import math
import re

from minimol.fluoro_model import AA


def reference_from_variant(sequence, mutation):
    if not isinstance(sequence, str) or not sequence or set(sequence) - set(AA):
        raise ValueError("canonical amino acid sequence required")
    if mutation == "wt":
        return sequence, 0
    result = list(sequence)
    seen = set()
    for token in mutation.split(":"):
        match = re.fullmatch(r"([A-Z])([1-9][0-9]*)([A-Z])", token)
        if match is None:
            raise ValueError("substitutions only")
        a, pos, b = match.groups()
        pos = int(pos) - 1
        if (
            a not in AA
            or b not in AA
            or a == b
            or pos in seen
            or not 0 <= pos < len(result)
            or sequence[pos] != b
        ):
            raise ValueError("mutation/variant mismatch")
        result[pos] = a
        seen.add(pos)
    if not 1 <= len(seen) <= 2:
        raise ValueError("one or two substitutions required")
    return "".join(result), len(seen)


def metadata(records, min_length=37, max_length=72, min_variants=1):
    references = {}
    clusters = {}
    bad = set()
    variants = {}
    counts = {}
    rejected = {}
    for i, row in enumerate(records):
        name = row["WT_name"]
        cluster = row["WT_cluster"]
        sequence = row["aa_seq"]
        mutation = row["mut_type"]
        try:
            if not isinstance(name, str) or not name or not isinstance(cluster, str) or not cluster:
                raise ValueError("reference name/cluster missing")
            reference, n = reference_from_variant(sequence, mutation)
            if not min_length <= len(reference) <= max_length:
                raise ValueError("reference length out of scope")
        except ValueError as error:
            key = str(error)
            rejected[key] = rejected.get(key, 0) + 1
            continue
        if (
            references.setdefault(name, reference) != reference
            or clusters.setdefault(name, cluster) != cluster
        ):
            bad.add(name)
        if n == 0:
            continue
        key = (name, sequence)
        counts[key] = counts.get(key, 0) + 1
        variants.setdefault(
            key,
            dict(
                row_index=i,
                source_name=row["name"],
                reference_id=name,
                mutant=mutation,
                variant=sequence,
                mutation_count=n,
                sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
            ),
        )
    variant_counts = {}
    for name, sequence in variants:
        variant_counts[name] = variant_counts.get(name, 0) + 1
    sparse = {name for name in references if variant_counts.get(name, 0) < min_variants}
    admitted = {
        name: dict(reference=seq, cluster=clusters[name])
        for name, seq in references.items()
        if name not in bad and name not in sparse
    }
    rows = []
    for key, row in variants.items():
        if key[0] in admitted:
            rows.append(dict(**row, input_copies=counts[key]))
    return (
        admitted,
        rows,
        dict(
            rejected_rows=rejected,
            inconsistent_references=sorted(bad),
            too_few_input_variants=sorted(sparse),
            duplicate_variant_rows_removed=sum(row["input_copies"] - 1 for row in rows),
            deduplication="First input row per exact(reference_id,variant sequence), before numeric labels",
        ),
    )


def distance_backend():
    try:
        import rapidfuzz
        from rapidfuzz.distance import Levenshtein

        return Levenshtein.normalized_similarity, dict(
            name="rapidfuzz", version=rapidfuzz.__version__
        )
    except ImportError:
        from minimol.protein_stability import similarity

        return similarity, dict(name="python_reference_dynamic_programming")


def grouped_roles(references, old_references, threshold=0.5):
    similarity, backend = distance_backend()
    nodes = {f"new:{k}": v["reference"] for k, v in references.items()}
    nodes.update({f"old:{k}": v for k, v in old_references.items()})
    parent = {key: key for key in nodes}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        parent[find(b)] = find(a)

    anchors = {}
    cluster_edges = 0
    for key, v in sorted(references.items()):
        node = f"new:{key}"
        if v["cluster"] in anchors:
            union(anchors[v["cluster"]], node)
            cluster_edges += 1
        else:
            anchors[v["cluster"]] = node
    ids = sorted(nodes)
    similarity_edges = 0
    direct_old_matches = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if a.startswith("old:") and b.startswith("old:"):
                continue
            score = similarity(nodes[a], nodes[b])
            if score >= threshold:
                union(a, b)
                similarity_edges += 1
                if a.startswith("old:") != b.startswith("old:"):
                    direct_old_matches.append(dict(a=a, b=b, edit_similarity=score))
    components = {}
    for node in ids:
        components.setdefault(find(node), []).append(node)
    fresh = []
    excluded = []
    for members in components.values():
        new = [key[4:] for key in members if key.startswith("new:")]
        if not new:
            continue
        old = [key[4:] for key in members if key.startswith("old:")]
        if old:
            excluded.append(dict(references=new, prior_assays=old))
        else:
            fresh.append(sorted(new))
    fresh.sort(
        key=lambda g: hashlib.sha256(("megascale_expansion_v1:" + ":".join(g)).encode()).hexdigest()
    )
    if len(fresh) < 10:
        raise ValueError("fewer than ten fresh reference components after prior quarantine")
    reserve = max(2, len(fresh) * 15 // 100)
    roles = {key: "excluded_prior_context" for group in excluded for key in group["references"]}
    for i, group in enumerate(fresh):
        role = "test" if i < reserve else "validation" if i < 2 * reserve else "train"
        roles.update({key: role for key in group})
    return dict(
        roles=roles,
        fresh_components=fresh,
        excluded_components=excluded,
        direct_old_matches=direct_old_matches,
        cluster_edges=cluster_edges,
        similarity_edges=similarity_edges,
        distance_backend=backend,
        edit_similarity_threshold=threshold,
        scope="Publisher WT_cluster plus edit similarity, not proven family/lab independence",
    )


def numeric_target(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None
