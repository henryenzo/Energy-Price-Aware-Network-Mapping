""" ABOUT THIS FILE. CREATED BY CLAUDE CODE ASSISTANT.
    Workaround for a scipy/macOS incompatibility, nothing to do with the models. Import it BEFORE anything that imports scipy.

    On macOS 26+ (this machine runs 27.0) dyld refuses to load the Fortran extensions of scipy's PROPACK
    (`__DATA/__thread_bss` has a zero-fill section type, but offset field is not zero), so `import scipy.sparse`
    raises an ImportError. It is imported here without anybody asking for it : gurobipy builds its MLinExpr on
    scipy.sparse, so the very first `gp.quicksum` over an MVar in generate_mapping_constraints drags the whole
    chain scipy.sparse -> csgraph -> sparse.linalg -> _eigen -> _svds -> _svdp -> _propack in, and every scenario
    of the batch dies in run_batch's except.

    PROPACK is only one of the three solvers of scipy.sparse.linalg.svds, which nothing in this project calls,
    so registering a stub for it costs nothing : the import chain goes through and scipy.sparse works. Any actual
    call to svds(solver='propack') raises instead of silently returning garbage.

    The real fix is scipy >= 1.16, whose wheels are built with a toolchain that macOS accepts -- but it requires
    Python >= 3.11 and this machine runs 3.10, hence this shim in the meantime.

"""

import sys
import types


def install():
    """ registers the four stub PROPACK extensions in sys.modules, unless a real scipy.sparse already loaded fine """
    if "scipy.sparse" in sys.modules:   # scipy got imported before us, so either it works or it's too late anyway
        return False
    package_name = "scipy.sparse.linalg._propack"
    if package_name in sys.modules:
        return False

    def unavailable(module_name, attribute):
        def raiser(*args, **kwargs):
            raise NotImplementedError(f"{module_name}.{attribute} is not available : scipy's PROPACK binaries do not load on this macOS, see scipy_propack_shim.py")
        return raiser

    package = types.ModuleType(package_name)
    package.__path__ = []   # a package, so `from ._propack import x` behaves
    for name in ("_spropack", "_dpropack", "_cpropack", "_zpropack"):
        module = types.ModuleType(f"{package_name}.{name}")
        module.__getattr__ = lambda attribute, module_name=name: unavailable(module_name, attribute)
        sys.modules[f"{package_name}.{name}"] = module
        setattr(package, name, module)
    sys.modules[package_name] = package
    return True


install()
