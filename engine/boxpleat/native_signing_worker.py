"""Parent-runtime native contour signing on the freshly emitted allocation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from .corigami_base import _save, CorigamiBaseError


def run(out):
    from .native_signing import sign_native_contours
    request = json.loads((out/'request.json').read_text())
    packing_path, tree_path = out/'native_packing.json', out/'native_input.json'
    result = sign_native_contours(json.loads(packing_path.read_text()),
        json.loads(tree_path.read_text()), out/'native_signing',
        request['deadline_monotonic'])
    if result.get('valid') is not True:
        status = result.get('status','UNRESOLVED')
        raise CorigamiBaseError('native_source_signing',
            'Fresh native contour signing did not produce a completely checked base: '+str(status),
            resource_unknown=status in ('UNRESOLVED','RESOURCE_UNKNOWN'))
    result['input_sha256'] = {path.name: sha256(path.read_bytes()).hexdigest() for path in (packing_path,tree_path)}
    _save(out/'native_signing_result.json', result)


if __name__ == '__main__':
    output = Path(sys.argv[1]).resolve()
    try:
        run(output)
    except Exception as error:
        diagnostics = getattr(error,'search_diagnostics',{})
        _save(output/'native_signing_failure.json', dict(reason=str(error),
            exception=type(error).__name__, timed_out=isinstance(error, TimeoutError),
            resource_unknown=getattr(error,'resource_unknown',False) is True or diagnostics.get('result') == 'RESOURCE_UNKNOWN',
            search_diagnostics=diagnostics))
        raise
