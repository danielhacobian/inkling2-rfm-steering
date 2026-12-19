import inspect

from optiq.models import install_vendored
from mlx_lm import load

install_vendored()

MODEL_ID = "mlx-community/Inkling-2-Mini-OptiQ-4bit"

model, tokenizer = load(MODEL_ID)

lm = model.model.language_model

print("\nLANGUAGE MODEL TYPE:")
print(type(lm))

print("\nSOURCE FILE:")
print(inspect.getfile(type(lm)))

print("\nATTRIBUTES:")
print(list(lm.keys()))

print("\nFORWARD PASS:")
print(inspect.getsource(type(lm).__call__))

print("\nAVAILABLE METHODS:")

for name, method in inspect.getmembers(
    type(lm), predicate=inspect.isfunction
):
    if not name.startswith("_"):
        print(name)