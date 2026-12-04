import re

import thai_codeswitch_asr


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", thai_codeswitch_asr.__version__)
