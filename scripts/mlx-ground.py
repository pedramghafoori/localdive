"""Private MLX process. No network or persistent image files."""

import base64
import io
import json
import sys

output = sys.stdout
sys.stdout = sys.stderr
from mlx_vlm import generate, load  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from PIL import Image  # noqa: E402

model, processor = load(sys.argv[1], trust_remote_code=False)
for line in sys.stdin:
    prompt, data = json.loads(line)
    image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    formatted = apply_chat_template(
        processor, model.config, prompt, num_images=1, enable_thinking=False
    )
    result = generate(
        model, processor, formatted, image=[image], max_tokens=80, temperature=0, verbose=False
    )
    print(json.dumps(result.text), file=output, flush=True)
    del line, data, image, prompt, result, formatted
