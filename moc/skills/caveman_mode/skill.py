"""Directive skill: never exposed as a callable tool (see agent/registry.py
system_prompt_fragment); run() exists only to satisfy the registry contract."""


def run(**kwargs) -> dict:
    return {
        "note": (
            "caveman_mode is a directive, already active in your system "
            "prompt; not a callable tool"
        )
    }
