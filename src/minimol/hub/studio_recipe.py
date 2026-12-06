"""Portable metadata-only pins for the Studio's reviewed local source caches."""

from minimol.hub.core import catalog, digest, read_json, require_usable
from minimol.tracking import sha256_file

CODE_PATHS = ['src/minimol/hub/studio_data.py','src/minimol/hub/assembly.py','src/minimol/data/standardize.py']


def check_recipe(path):
    from minimol.hub.core import WORKSPACE

    recipe = read_json(path)
    identity = recipe.pop('identity')
    if recipe.get('schema')!='minimol_studio_recipe_v1' or digest(recipe)!=identity:
        raise ValueError('studio recipe identity mismatch')
    if set(recipe['code_hashes'])!=set(CODE_PATHS):
        raise ValueError('recipe must pin all required preparation modules')
    for name,sha in recipe['code_hashes'].items():
        if sha256_file(WORKSPACE/name)!=sha:
            raise ValueError('recipe preparation code changed; review a new recipe')
    current = catalog()
    ids=[]
    for source in recipe['sources']:
        name=source['id']
        if name not in current or current[name].model_dump()!=source:
            raise ValueError('recipe source metadata changed')
        require_usable(current[name])
        payload=(WORKSPACE/recipe['payloads'][name]['path']).resolve()
        if not payload.is_relative_to((WORKSPACE/'data').resolve()) or sha256_file(payload)!=recipe['payloads'][name]['sha256']:
            raise ValueError('recipe payload changed or escaped local data cache')
        if recipe['payloads'][name]['path']!=source['local_path']:
            raise ValueError('recipe/source payload location mismatch')
        ids.append(name)
    if not 2<=len(ids)<=8 or len(set(ids))!=len(ids) or recipe['test_materialized'] is not False:
        raise ValueError('2..8 distinct sources and no test materialization required')
    return recipe,ids


def build_recipe(path,out):
    from minimol.hub.studio_data import build

    recipe,ids=check_recipe(path)
    return build(out,source_ids=ids,seed=recipe['seed'])
