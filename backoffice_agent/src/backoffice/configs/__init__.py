# Marks the configs directory as a package so the YAML files inside it ship
# with the wheel and Hydra can resolve config_path="configs" relative to the
# modules beside it. Composition lives in the YAML; schemas and defaults stay
# in config_models.py.
