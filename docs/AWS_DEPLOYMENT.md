# Deploying RAGOps on AWS (EC2)

This guide deploys the stack to a **single EC2 instance** using Docker Compose,
with images published to GitHub Container Registry (GHCR) and deployed by the
existing `cd.yml` workflow over SSH. It is the smallest change from the local
setup and keeps all twelve containers on one host.

> For a managed multi-service deployment, the same images can also run on
> ECS/Fargate or EKS. This guide intentionally uses EC2 + Compose because the
> repository already ships `docker-compose.yml` and a production overlay.

---

## Architecture

```
GitHub push to main
   -> ci.yml        (tests + image builds)
   -> cd.yml        (publish 5 images to ghcr.io/<owner>/ragops-*)
   -> SSH to EC2    (docker compose pull + up -d)

Internet -> EC2 security group :8000 -> HAProxy -> gateway -> retrieval/generation/embedding -> Qdrant
```

Infrastructure images (Qdrant, HAProxy, Prometheus, Grafana, Loki, Promtail,
cAdvisor) are pulled from Docker Hub; only the five Python services come from GHCR.

---

## Step 1 — Launch the EC2 instance

1. AWS Console -> **EC2 -> Launch instance**.
2. AMI: **Amazon Linux 2023** (or Ubuntu 24.04 LTS — commands differ slightly).
3. Instance type: **t3.xlarge or m6i.xlarge** (16 GB RAM). The stack needs
   roughly 7 GB; `t3.medium` will not be enough.
4. Storage: **40 GB gp3** (Docker layers, Qdrant data, OCR cache).
5. Key pair: create/select one and save the `.pem` file locally.
6. Security group inbound rules:

   | Port | Source | Purpose |
   |---|---|---|
   | 22 | Your IP only | SSH |
   | 8000 | `0.0.0.0/0` (or your IP) | Public app/API |

   Do **not** open 6333, 8005, 8404, 3000 or 9090 publicly. Reach those over an
   SSH tunnel (see Step 8).

7. Launch and note the **Public IPv4 address**.

---

## Step 2 — Install Docker and Compose

SSH in:

```bash
chmod 600 ~/ragops-key.pem
ssh -i ~/ragops-key.pem ec2-user@<PUBLIC_IP>        # Ubuntu: ubuntu@<PUBLIC_IP>
```

**Amazon Linux 2023:**

```bash
sudo dnf update -y
sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user

sudo mkdir -p /usr/local/lib/docker/cli-plugins
sudo curl -SL https://github.com/docker/compose/releases/download/v2.29.7/docker-compose-linux-x86_64 \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
```

**Ubuntu 24.04:**

```bash
sudo apt update && sudo apt install -y docker.io docker-compose-plugin git
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
```

Log out and back in so the Docker group takes effect, then verify:

```bash
docker --version
docker compose version
```

---

## Step 3 — Clone the repository and configure it

```bash
sudo mkdir -p /opt/ragops
sudo chown ec2-user:ec2-user /opt/ragops      # Ubuntu: ubuntu:ubuntu
cd /opt/ragops

git clone https://github.com/<owner>/<repo>.git .
cp .env.example .env
chmod 600 .env
```

Edit `.env` with real values:

```bash
nano .env
```

Recommended production values:

```ini
ENVIRONMENT=prod
LLM_PROVIDER=groq
LLM_API_KEY=gsk_...
LLM_MODEL=qwen/qwen3.8-27b
LLM_MAX_TOKENS=2048
OCR_BACKEND=rapidocr
ADMIN_TOKEN=<random-string>
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=<strong-password>
INGEST_ON_STARTUP=true
```

`data/raw/*.pdf` comes from the repository, so the corpus is ready to index.

---

## Step 4 — Get the images onto EC2

### Option A (recommended): use the images published by `cd.yml`

On your machine, push to `main` first and wait for the CD workflow to finish.
Then create a GitHub Personal Access Token with **read:packages** scope and use
it on the server:

```bash
export CR_PAT=<github-pat>
echo "$CR_PAT" | docker login ghcr.io -u <github-username> --password-stdin

export GITHUB_REPOSITORY_OWNER=<owner>        # lowercase GHCR namespace
export IMAGE_TAG=<commit-sha-from-cd>         # or 'latest' for the newest build

docker compose -f docker-compose.yml -f docker-compose.prod.yml pull
```

### Option B: build on the instance

```bash
docker compose build
```

This works but is much slower (model prefetch + pip installs) and needs the
extra RAM. Option A is preferred.

---

## Step 5 — Start the stack

```bash
cd /opt/ragops
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d

docker compose ps
curl -s http://127.0.0.1:8000/health
```

Expected: all containers `Up`, and `{"status":"ok","service":"gateway",...}`.

The Compose `restart: unless-stopped` policies plus `systemctl enable docker`
mean the stack comes back after a reboot.

---

## Step 6 — Create the vector embeddings

```bash
curl -s -X POST 'http://127.0.0.1:8005/ingest?scan=true&wait=true'

curl -s http://127.0.0.1:8000/v1/stats | python3 -m json.tool
```

Look for `"points_count": 63` and `"status": "green"`. The ingest job should
report all five PDFs as `indexed`.

---

## Step 7 — Verify from your laptop

```text
http://<PUBLIC_IP>:8000/
```

Ask a question such as *"What are the major exclusions under the home insurance
policy?"*. You should get a cited answer.

---

## Step 8 — Reach internal dashboards safely

Forward ports over SSH instead of exposing them:

```bash
ssh -i ~/ragops-key.pem -L 3000:localhost:3000 -L 8404:localhost:8404 \
  ec2-user@<PUBLIC_IP>
```

Then open:

- Grafana: http://localhost:3000 (`admin` / your `GRAFANA_ADMIN_PASSWORD`)
- HAProxy stats: http://localhost:8404/stats
- Qdrant: http://localhost:6333/dashboard (add `-L 6333:localhost:6333`)
- Prometheus: http://localhost:9090 (add `-L 9090:localhost:9090`)

---

## Step 9 — Connect GitHub Actions CD (optional but recommended)

In the GitHub repo, go to **Settings -> Secrets and variables -> Actions**.

**Variables**

| Variable | Value |
|---|---|
| `DEPLOY_ENABLED` | `true` |

**Secrets**

| Secret | Value |
|---|---|
| `DEPLOY_HOST` | EC2 public IP |
| `DEPLOY_USER` | `ec2-user` (Amazon Linux) or `ubuntu` |
| `DEPLOY_SSH_KEY` | Contents of the `.pem` private key |
| `DEPLOY_PATH` | `/opt/ragops` |
| `DEPLOY_PORT` | `22` (optional) |
| `GHCR_TOKEN` | PAT with `read:packages` (optional; falls back to `GITHUB_TOKEN`) |

After that, every push to `main` publishes the images and runs:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml pull
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --remove-orphans
```

on the instance, using `IMAGE_TAG=<git sha>` passed by the workflow.

---

## Step 10 — Hardening and persistence (recommended)

1. **Restrict port 8000** to your IP or put an **Application Load Balancer**
   with an ACM certificate in front. Then the instance security group only
   allows traffic from the ALB security group on port 8000.
2. **TLS**: terminate at the ALB (HTTPS 443 -> HTTP 8000) and use Route 53 for
   a domain name.
3. **Backups**: Qdrant data is in the Docker named volume
   `ragops_qdrant_storage`, stored on the instance EBS volume. Take regular EBS
   snapshots. For a consistent snapshot:
   ```bash
   docker compose stop qdrant
   # create EBS snapshot in AWS Console/CLI here
   docker compose start qdrant
   ```
   Alternatively use Qdrant's snapshot API:
   ```bash
   curl -X PUT 'http://127.0.0.1:6333/collections/policy_chunks/snapshots?wait=true'
   ```
4. **Logs**: container logs are also written to the `ragops_logs` volume and
   shipped to Loki; view them in Grafana or with `docker compose logs -f`.
5. **Updates**: keep the host patched with `sudo dnf update -y` / `sudo apt
   upgrade -y` and periodically restart Docker (`sudo systemctl restart docker`).

---

## Troubleshooting

| Symptom | Check |
|---|---|
| Cannot SSH | Security group port 22 source, key permissions (`chmod 600`) |
| `docker: permission denied` | Re-login after `usermod -aG docker` |
| `docker compose: not found` | Compose plugin path / install step |
| GHCR pull `denied` | PAT `read:packages`, `docker login ghcr.io`, lowercase `GITHUB_REPOSITORY_OWNER` |
| App 502/503 | `docker compose logs gateway retrieval generation embedding` |
| No embeddings | Run Step 6; check `curl localhost:8005/ingest/jobs` |
| Out of memory | Use a larger instance type; check `free -h` and `docker stats` |
| Port 8000 timeout | Security group inbound rule and `docker compose ps` |

---

## Teardown / cost

```bash
docker compose down        # stop containers, keep data
docker compose down -v     # also wipe Qdrant/Grafana/Prometheus data
```

Terminate the EC2 instance in the AWS Console when not needed. A `t3.xlarge`
running 24/7 is roughly $120/month in `us-east-1` (on-demand), plus EBS and
data-transfer costs.
