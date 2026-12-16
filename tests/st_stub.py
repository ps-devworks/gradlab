"""A stand-in for the `streamlit` module so the app script can be executed in tests
without a browser. Widgets return their default values (or values from PRESS / VALUES);
everything that would draw is recorded in CALLS."""
import sys
import types

CALLS = []
PRESS = set()          # button keys that should report "clicked"
VALUES = {}            # widget key -> value to return


class _Box:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(_api, name)


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def _record(name):
    def f(*a, **k):
        CALLS.append((name, a, k))
        if name == "pyplot":
            import matplotlib.pyplot as plt
            fig = a[0] if a else k.get("fig")
            if fig is not None:
                fig.canvas.draw()             # actually render, to catch plotting errors
                plt.close(fig)
        return _Box()
    return f


class _Api:
    session_state = _State()

    def __getattr__(self, name):
        return _record(name)

    def _val(self, key, default):
        return VALUES.get(key, default)

    def selectbox(self, label, options, index=0, key=None, **k):
        options = list(options)
        return self._val(key, options[index])

    def radio(self, label, options, index=0, key=None, **k):
        options = list(options)
        return self._val(key, options[index])

    def multiselect(self, label, options, default=None, key=None, **k):
        return self._val(key, list(default or []))

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **k):
        return self._val(key, value if value is not None else min_value)

    def select_slider(self, label, options=(), value=None, key=None, **k):
        return self._val(key, value if value is not None else list(options)[0])

    def number_input(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **k):
        return self._val(key, value if value is not None else (min_value or 0))

    def button(self, label, key=None, **k):
        CALLS.append(("button", (label,), k))
        return key in PRESS

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Box() for _ in range(n)]

    def tabs(self, names):
        return [_Box() for _ in names]

    def cache_data(self, func=None, **k):
        return func if func else (lambda f: f)

    def empty(self):
        return _Box()

    def container(self, **k):
        return _Box()

    def expander(self, *a, **k):
        return _Box()

    def progress(self, *a, **k):
        return _Box()


_api = _Api()
module = types.ModuleType("streamlit")
for _n in dir(_Api):
    if not _n.startswith("__"):
        setattr(module, _n, getattr(_api, _n))
module.__getattr__ = lambda name: getattr(_api, name)
module.session_state = _api.session_state


components_pkg = types.ModuleType("streamlit.components")
components_v1 = types.ModuleType("streamlit.components.v1")


def _component_html(body, height=None, **k):
    CALLS.append(("components.html", (body,), {"height": height}))


components_v1.html = _component_html
components_pkg.v1 = components_v1
module.components = components_pkg


def install():
    sys.modules["streamlit"] = module
    sys.modules["streamlit.components"] = components_pkg
    sys.modules["streamlit.components.v1"] = components_v1
    return module
