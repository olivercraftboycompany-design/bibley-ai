# Bibley Cloud LoRA (Cloudflare Workers AI)

`bibley_cloud_lora_gemma2b.ipynb` is a Kaggle notebook (free T4 GPU) that trains a small "Bibley" LoRA adapter
from the public-domain KJV plus hand-written Bibley persona examples. It saves the adapter in the format
Cloudflare Workers AI needs (`adapter_config.json` with `model_type`, plus `adapter_model.safetensors`, rank 8, under 300 MB)
and zips it for download.

**Base model:** Cloudflare retired `@cf/google/gemma-2b-it-lora` on 20 Nov 2026 (calls return error 5028), so the
notebook trains on `mistralai/Mistral-7B-Instruct-v0.2` for `@cf/mistral/mistral-7b-instruct-v0.2-lora` by default.
A `BASE_CHOICE = "gemma2b"` switch is kept in case Cloudflare brings Gemma back.

Upload:

```bash
npx wrangler ai finetune create @cf/mistral/mistral-7b-instruct-v0.2-lora bibley-cloud-lora ./bibley-cloud-lora
```

Worker:

```js
const r = await env.AI.run("@cf/mistral/mistral-7b-instruct-v0.2-lora", { messages, lora: "bibley-cloud-lora" });
```

No secrets are stored here. The Hugging Face token is read from Kaggle Secrets (`HF_TOKEN`).
