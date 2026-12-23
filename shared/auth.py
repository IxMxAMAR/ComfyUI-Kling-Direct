"""API key authentication base class for ComfyUI nodes."""


_KEY_PLACEHOLDER = "<API key: only IxMxAMAR nodes can read it here>"


class ApiKey(str):
    """A typed API key on its way to an api_key input.

    The text is only a placeholder, so linking it into a prompt, a file name or a preview
    shows that instead of the key. typed_key() reads the key where a request is built.
    """

    def __new__(cls, key: str):
        self = super().__new__(cls, _KEY_PLACEHOLDER)
        self._api_key = key
        return self

    def __getattribute__(self, name):
        # A format string such as "{a._api_key}" must not reach the key.
        if name in ("_api_key", "__dict__"):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce_ex__(self, protocol):
        return str, (str(self),)


def typed_key(value) -> str:
    """Return the key behind an ApiKey, or a plain string as typed, stripped."""
    try:
        value = object.__getattribute__(value, "_api_key")
    except AttributeError:
        pass
    return (value or "").strip()


def check_key(key: str, service: str) -> str:
    """Return key, or raise without quoting it if it can't be sent in an HTTP header."""
    if key == _KEY_PLACEHOLDER:
        raise ValueError(f"Connect the {service} API key node directly to this input, or type the key here.")
    if not (key.isascii() and key.isprintable()):
        raise ValueError(f"The {service} API key contains a line break or another invalid character.")
    return key


def protect_key(value):
    """Return a typed key as an ApiKey, or "" if nothing was typed."""
    key = typed_key(value)
    return ApiKey(key) if key else ""


class DualKeyAPIKeyNode:
    """Dual API key authentication node (access_key + secret_key).

    The node only passes on what was typed into it. Blank values are resolved
    from the environment where the request is built, never here.

    Subclasses should set:
        ENV_VAR_ACCESS: str  - env var used when the access key is blank
        ENV_VAR_SECRET: str  - env var used when the secret key is blank
        SERVICE_NAME: str    - display name (e.g. "Kling AI")
    """

    ENV_VAR_ACCESS: str = ""
    ENV_VAR_SECRET: str = ""
    SERVICE_NAME: str = "API"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "access_key": ("STRING", {
                    "default": "",
                    "password": True,
                    "tooltip": (
                        f"Your {cls.SERVICE_NAME} access key. "
                        f"Leave blank to use the {cls.ENV_VAR_ACCESS} environment variable."
                    ),
                }),
                "secret_key": ("STRING", {
                    "default": "",
                    "password": True,
                    "tooltip": (
                        f"Your {cls.SERVICE_NAME} secret key. "
                        f"Leave blank to use the {cls.ENV_VAR_SECRET} environment variable."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("access_key", "secret_key")
    FUNCTION = "provide_keys"
    CATEGORY = "Kling AI/Auth"

    def provide_keys(self, access_key: str = "", secret_key: str = "") -> tuple:
        return (protect_key(access_key), protect_key(secret_key))
