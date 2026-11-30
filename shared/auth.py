"""API key authentication base class for ComfyUI nodes."""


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
        return (access_key.strip() if access_key else "", secret_key.strip() if secret_key else "")
