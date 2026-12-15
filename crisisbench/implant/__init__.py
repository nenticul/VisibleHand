"""Randomized memory implants: known doses of outcome memory, through known channels, in real models.

design   which country-years receive outcome text and which receive placebo text; the corpora
train    a LoRA adapter per channel and dose, saved in the PEFT format vLLM serves
run      the masking conditions on every adapter, through the ordinary runner
See docs/research/implant.md.
"""
