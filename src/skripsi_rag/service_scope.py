"""Explicit target-to-service context membership for scanner reviews only.
No automatic ownership inference; CVE applicability retains its exact asset scope.
"""
import json
import os
import tempfile
from pathlib import Path
from collections.abc import Mapping

SERVICE_PATH = Path('data/business_services.json')


def load_services(path=SERVICE_PATH):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Invalid saved business services')
    for target, service in data.items():
        if not isinstance(target, str) or not isinstance(service, dict) or not isinstance(service.get('name'), str) or not isinstance(service.get('asset_ids'), list) or not all(isinstance(a, str) and a for a in service['asset_ids']):
            raise ValueError('Invalid saved business service')
    return data


def validate_members(ids, assets):
    if not isinstance(ids, (list, tuple)) or not ids or not all(isinstance(a, str) and a for a in ids) or len(set(ids)) != len(ids):
        raise ValueError('Select one or more distinct service assets.')
    if any(a not in assets or not isinstance(assets[a], Mapping) or assets[a].get('asset_id') != a for a in ids):
        raise ValueError('Service contains a missing or invalid inventory asset. Update its membership.')
    synthetic = {str(assets[a].get('is_synthetic', False)).lower() == 'true' for a in ids}
    if len(synthetic) > 1:
        raise ValueError('Keep synthetic and reported/real assets in separate services.')
    return list(ids)


def save_service(target, name, ids, assets, path=SERVICE_PATH):
    if not isinstance(target, str) or not target.strip() or not isinstance(name, str) or not name.strip():
        raise ValueError('A scan target and service name are required.')
    ids = validate_members(ids, assets)
    path = Path(path)
    services = load_services(path)
    services[target] = {'name': name.strip()[:160], 'asset_ids': ids}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.services-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as file:
            json.dump(services, file, ensure_ascii=False, indent=2)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return services[target]


def validate_service_scopes(scopes, assets, target_assets):
    if not isinstance(scopes, Mapping):
        raise ValueError('Service scopes must be keyed by exact scan target.')
    result = {}
    for target, service in scopes.items():
        if target not in target_assets or not isinstance(service, Mapping) or not isinstance(service.get('name'), str) or not service['name'].strip():
            raise ValueError('Invalid service scope.')
        ids = validate_members(service.get('asset_ids'), assets)
        if target_assets[target] not in ids:
            raise ValueError('The technical asset or internal grouping anchor must belong to the selected service.')
        result[target] = {'name': service['name'].strip()[:160], 'asset_ids': ids}
    return result
