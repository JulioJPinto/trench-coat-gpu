# Trench Coat GPU

**Zero GPUs. 12 Durable Objects in a trench coat.**

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) runs on Cloudflare CPUs. On first use, each Durable Object loads its own INT8 weight shard from R2. Eight run three transformer layers each; four split the vocabulary for embeddings and output scoring. One Worker coordinates the forward pass. No external inference API is used.

![Animated token flow: one Worker coordinates eight layer shards in order and four vocabulary shards that score the output.](docs/token-loop.gif)

## How the model is split

```mermaid
flowchart TB
    Client["CLI or browser<br/>Tokenize the prompt and decode the reply"]
    W["Coordinator Worker<br/>Returns one token ID per step"]
    V["4 vocabulary DOs<br/>37,984 rows per shard"]
    R2[("R2: 12 INT8 weight shards")]
    subgraph Layers["8 layer DOs · whole transformer layers"]
        direction LR
        L0["1–3"] --> L1["4–6"] --> L2["7–9"] --> L3["10–12"]
        L3 --> L4["13–15"] --> L5["16–18"] --> L6["19–21"] --> L7["22–24"]
    end
    Client <-->|"token IDs"| W
    W <-->|"embedding lookups and output scores"| V
    W -->|"Float32 activations"| L0
    L7 -->|"final activations"| W
    R2 -.->|"load on cold start"| V
    R2 -.->|"load on cold start"| Layers
```

[The coordinator](coordinator.mjs) calls every shard by RPC. The arrows between layer DOs show the order of computation, not direct calls between DOs. At the output, the four vocabulary DOs score their slices in parallel; the coordinator picks the best of their four candidates.

## One generation step and the KV cache

```mermaid
sequenceDiagram
    participant C as Client
    participant W as Coordinator
    participant V as Vocabulary DOs
    participant L as Layer DOs
    participant DB as SQLite in each layer DO
    C->>W: POST /step with session, position, and input token IDs
    Note over C,W: First step sends the prompt. Decode steps send the previous token.
    W->>V: Embed input token IDs
    V-->>W: Embedding vectors
    loop Each of the eight layer DOs in order
        W->>L: Forward activations for this session and position
        opt Continuing a session whose prefix is no longer in RAM
            L->>DB: Read cached key/value blocks
            DB-->>L: Restore the prefix
        end
        L->>DB: Append key/value pairs for new positions
        L-->>W: Return updated activations
    end
    W->>V: Score the last activation on all four shards
    V-->>W: Return best candidate per shard
    W-->>C: Return the winning token ID
```

The first step processes the prompt as a batch (*prefill*); subsequent steps process one new token at a time. [Each layer DO](stage.mjs) keeps one hot attention cache in RAM and persists session blocks to SQLite. The browser can reuse a cached prefix across turns and replay the available context if the cache is missing or has passed its 15-minute idle timeout.

## Run locally

With Node 26 and Rust installed via rustup:

```sh
git clone https://github.com/JulioJPinto/trench-coat-gpu.git
cd trench-coat-gpu
npm ci
rustup target add wasm32-unknown-unknown
npm run build
base=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775
curl -fsSL "$base/model.safetensors" -o qwen.safetensors
curl -fsSL "$base/tokenizer.json" -o tokenizer-qwen.json
curl -fsSL "$base/tokenizer_config.json" -o tokenizer-qwen-config.json
node pack.mjs
npm test -- --restore --reset-cache
npm start -- 'What is DNS?'
```

`pack.mjs` verifies the checkpoint SHA-256 and quantizes each matrix row to INT8 with a scale. The CLI seeds local R2 in Miniflare. The model weights and generated files are not committed. The CLI accepts up to 192 input tokens (including the chat template) and generates up to 64 new tokens.

## Optional edge deployment

Use your own Cloudflare account. Authenticate Wrangler and set `CLOUDFLARE_ACCOUNT_ID` if you have more than one account.

```sh
npx wrangler r2 bucket create do-llm-qwen-weights
for shard in shards/qwen-*; do
  npx wrangler r2 object put "do-llm-qwen-weights/$(basename "$shard")" --file "$shard" --remote
done
node deploy.mjs stages
node deploy.mjs gateway
node run.mjs --edge 'What is DNS?'
```

The model Workers are private. `node deploy.mjs gateway` generates `.edge/secret.json` on first deployment; keep it private and reuse it so the gateway and chat Worker share the same key. Append `--dry-run` to the `stages` or `gateway` command to check packaging without uploading.

For the browser UI, `npm run chat:deploy` deploys a Worker with no public route by default. **Configure Cloudflare Access for the whole chat hostname before attaching a route or enabling `workers.dev`.** The API trusts Access at the perimeter; it is not a standalone authentication endpoint. The browser tokenizes locally and can use up to 448 input tokens and 64 new tokens per reply.
