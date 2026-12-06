import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "repository_hygiene",
    Path(__file__).resolve().parents[2] / "scripts/check_repository_hygiene.py",
)
hygiene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hygiene)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "hygiene@example.invalid")
    git(tmp_path, "config", "user.name", "Hygiene fixture")
    return tmp_path


def test_data_local_state_credentials_and_weights_are_blocked_but_source_allowed():
    for path in [
        "data/new/table.csv",
        "artifacts/model.json",
        "weights.safetensors",
        "nested/.env.production",
        ".aws/credentials",
        "run.sqlite",
        "state.ses",
        "training.jsonl",
        "nested/secret.pem",
        "dataset.csv",
        "model.bin",
    ]:
        assert hygiene.path_issues(path), path
    for path in [
        "src/minimol/model.py",
        "configs/data/source.json",
        "LICENSES/data_registry.csv",
        ".env.example",
        "docs/result.md",
        "docs/assets/plot.svg",
        ".github/workflows/ci.yml",
    ]:
        assert not hygiene.path_issues(path), path


def test_high_confidence_tokens_detected_without_echoing_values(repo):
    token = "hf_" + "a" * 35
    (repo / "config.txt").write_text(token)
    report = hygiene.audit(repo)
    assert report["status"] == "FAIL"
    assert report["findings"][0]["rule"] == "huggingface_token"
    assert token not in str(report)
    assert "line" not in report["findings"][0] and "value" not in report["findings"][0]


def test_staged_secret_is_checked_even_when_worktree_already_clean(repo):
    token = "ghp_" + "a" * 38
    p = repo / "config.txt"
    p.write_text(token)
    git(repo, "add", "--", "config.txt")
    p.write_text("redacted")
    report = hygiene.audit(repo)
    assert any(f["scope"] == "index" and f["rule"] == "github_token" for f in report["findings"])
    assert not any(f["scope"] == "worktree" for f in report["findings"])
    assert token not in str(report)


def test_ignored_payload_not_candidate_but_force_added_payload_still_blocked(repo):
    (repo / ".gitignore").write_text("/data/\n")
    p = repo / "data/table.csv"
    p.parent.mkdir()
    p.write_text("x\n1\n")
    assert hygiene.audit(repo)["status"] == "PASS"
    git(repo, "add", "-f", "--", "data/table.csv")
    assert any(
        f["scope"] == "index" and f["rule"] == "private_or_generated_root"
        for f in hygiene.audit(repo)["findings"]
    )


def test_history_finds_deleted_secret_and_current_mode_stays_clean(repo):
    p = repo / "private.txt"
    token = "sk-" + "a" * 40
    p.write_text(token)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture")
    git(repo, "rm", "-q", "--", "private.txt")
    git(repo, "commit", "-qm", "remove fixture")
    assert hygiene.audit(repo)["status"] == "PASS"
    report = hygiene.audit(repo, history=True)
    assert report["counts"]["history_commits"] == 2
    assert any(f["scope"] == "history" and f["rule"] == "openai_token" for f in report["findings"])
    assert token not in str(report)


def test_symlinks_are_not_followed_and_large_files_rejected(repo, tmp_path_factory):
    external = tmp_path_factory.mktemp("outside") / "secret.txt"
    external.write_text("hf_" + "z" * 35)
    (repo / "link.txt").symlink_to(external)
    big = repo / "large.txt"
    with big.open("wb") as f:
        f.truncate(hygiene.MAX_BYTES + 1)
    report = hygiene.audit(repo)
    rules = [f["rule"] for f in report["findings"]]
    assert "symlink_or_path_escape" in rules and "file_exceeds_5MiB" in rules
    assert "huggingface_token" not in rules


def test_real_gitignore_covers_future_payloads_and_preserves_registry_and_templates(repo):
    root = Path(__file__).resolve().parents[2]
    (repo / ".gitignore").write_text((root / ".gitignore").read_text())
    ignored = [
        "data/new_source/raw.json",
        "artifacts/run/model.pt",
        "model.safetensors",
        "outside/result.parquet",
        ".env.local",
        ".aws/credentials",
        "state.ses",
        "training.jsonl",
        "weights.hdf5",
        "nested/run.csv",
        ".codex/config.json",
    ]
    for name in ignored:
        assert git(repo, "check-ignore", "--", name).strip(), name
    for name in [
        "LICENSES/data_registry.csv",
        ".env.example",
        "configs/data/source.json",
        "docs/Repository_Layout.md",
        "src/minimol/model.py",
    ]:
        result = subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "--", name], capture_output=True
        )
        assert result.returncode == 1, name


def test_tracked_only_ignores_untracked_content_but_not_tracked_worktree_changes(repo):
    p = repo / "source.py"
    p.write_text("value = 1\n")
    git(repo, "add", "source.py")
    (repo / "untracked.txt").write_text("hf_" + "a" * 35)
    assert hygiene.audit(repo, tracked_only=True)["status"] == "PASS"
    p.write_text("hf_" + "b" * 35)
    assert hygiene.audit(repo, tracked_only=True)["status"] == "FAIL"


@pytest.mark.parametrize(
    "kind",
    [
        "private_key",
        "aws_access_key",
        "aws_secret_assignment",
        "slack_token",
        "github_token",
        "openai_token",
    ],
)
def test_other_secret_families(kind):
    examples = {
        "private_key": "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
        "aws_access_key": "AKIA" + "A" * 16,
        "aws_secret_assignment": "aws_secret_access_key=" + "a" * 40,
        "slack_token": "xoxb-" + "a" * 30,
        "github_token": "github_pat_" + "a" * 45,
        "openai_token": "sk-proj-" + "a" * 40,
    }
    assert kind in hygiene.content_issues(examples[kind].encode())
    assert not hygiene.content_issues(b'api_key = os.environ.get("API_KEY")')
    assert hygiene.path_issues("nested/.aws/config")


def test_secret_shaped_filenames_are_redacted_too(repo):
    token = 'hf_' + 'a' * 35
    (repo / ('.env.' + token)).write_text('local settings')
    report = hygiene.audit(repo)
    assert report['status'] == 'FAIL'
    assert token not in str(report)
    assert '[REDACTED]' in report['findings'][0]['path']
