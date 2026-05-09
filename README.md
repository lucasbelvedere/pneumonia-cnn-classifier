# pneumonia-cnn-classifier

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white) ![AWS](https://img.shields.io/badge/AWS-232F3E?logo=amazonwebservices&logoColor=white) ![AWS Lambda](https://img.shields.io/badge/AWS%20Lambda-FF9900?logo=awslambda&logoColor=white) ![API Gateway](https://img.shields.io/badge/API%20Gateway-FF4F8B?logo=amazonapigateway&logoColor=white) ![Amazon ECR](https://img.shields.io/badge/Amazon%20ECR-FF9900?logo=amazonecr&logoColor=white) ![Terraform](https://img.shields.io/badge/Terraform-7B42BC?logo=terraform&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

A hands-on ML + cloud project: I fine-tune a pretrained ResNet18 on a chest X-ray dataset to classify images as NORMAL vs PNEUMONIA, package the trained model into a Docker image, push it to Amazon ECR, and serve it as a serverless inference endpoint behind API Gateway. All of it is described in Terraform so the AWS side spins up and tears down with a single command.

The goal here is learning, not productionizing. A 200 MB+ container Lambda is rarely the right call for a real ML API (cold-start latency alone makes it questionable), but it's an excellent way to wire up Docker → ECR → Lambda → API Gateway end-to-end and feel every gotcha along the way.

## Tested on

- OS: Ubuntu 25.04
- Python: 3.11 (inference container), 3.12 (training)
- PyTorch: 2.4.1 (CPU-only wheels inside the container)
- Dataset: `paultimothymooney/chest-xray-pneumonia` (Kaggle, pulled via `kagglehub`)
- Terraform: v1.14.x
- AWS provider: `hashicorp/aws ~> 5.0`
- Lambda base image: `public.ecr.aws/lambda/python:3.11`
- Region: `us-west-1`

## Why this stack?

- **PyTorch + ResNet18**: small enough to fine-tune on a single consumer GPU and ship as a 44 MB state dict that fits comfortably inside the Lambda container image without an S3 round-trip.
- **Container-based Lambda**: the 250 MB zip-based Lambda code limit can't fit PyTorch + torchvision. Container images give 10 GB of headroom.
- **API Gateway HTTP API (v2)**: cheaper and simpler than REST API for a single endpoint, and supports the same Lambda proxy integration.
- **Terraform**: declarative and idempotent. The whole AWS sandbox is in `.tf` files and tears down with `terraform destroy`. Useful when the goal is to *demonstrate* a deploy, not pay for it indefinitely.

## Project structure

```
pneumonia-cnn-classifier/
├── README.md
├── .gitignore
├── .dockerignore
├── .env                                # AWS_REGION, AWS_ACCOUNT_ID, ECR_REPO (gitignored)
├── build.sh                            # build + push the inference image to ECR
├── requirements.txt                    # training-time deps (NOT used by the container)
├── training/
│   ├── main.ipynb                      # ResNet18 fine-tune on the Kaggle X-ray dataset
│   └── pneumonia_classifier.pth        # state_dict from the trained model (gitignored, 44 MB)
├── inference/
│   ├── Dockerfile                      # Lambda Python 3.11 base, CPU torch, model baked in
│   └── main.py                         # Lambda handler, base64 image in, prediction out
└── infrastructure/
    ├── provider.tf                     # AWS provider + version pinning + region
    └── main.tf                         # ECR (data), IAM, Lambda, API Gateway HTTP API
```

## Prerequisites

- An AWS account + an IAM user with admin permissions for the bootstrap
- AWS CLI v2 configured (`aws sts get-caller-identity` must succeed)
- Terraform ≥ 1.5
- Docker Engine (daemon + CLI; no need for Docker Desktop)
- Python 3.12 + a venv if you want to actually re-train the model

## Setup

### 1. Configure AWS credentials

```bash
aws configure        # writes to ~/.aws/credentials
aws sts get-caller-identity
```

### 2. Create `.env` at the repo root

```
AWS_REGION=us-west-1
AWS_ACCOUNT_ID=123456789012
ECR_REPO=pneumonia-classifier
```

`build.sh` sources this file. `.env` is in `.gitignore` for a reason. Never commit it.

### 3. Create the ECR repository

`main.tf` reads ECR via a `data` block, so the repo has to exist before `terraform apply`. Create it once:

```bash
aws ecr create-repository --repository-name pneumonia-classifier --region us-west-1
```

(Alternatively, change `main.tf` to `resource "aws_ecr_repository" "inference"` so Terraform creates it. You'll then have to `terraform apply -target=aws_ecr_repository.inference` first to break the chicken-and-egg with the Lambda. See *What I learned*.)

## Training the model

The notebook in `training/main.ipynb`:
1. Pulls the Kaggle chest X-ray dataset via `kagglehub`.
2. Wraps it in a custom `PneumoniaDataset` that loads PNG/JPEG, resizes to 224×224, converts to tensor, and normalizes with ImageNet mean/std.
3. Loads `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` and replaces the final fully-connected layer with a 2-output head (NORMAL / PNEUMONIA).
4. Fine-tunes for ~20 epochs with `CrossEntropyLoss` + Adam, evaluating on the validation split each epoch.
5. Saves the trained `state_dict` to `pneumonia_classifier.pth`.

If you don't want to re-train, the existing checkpoint is what the inference container loads. It's 44 MB and excluded from git, so copy it into `training/` before building the image.

## Building and pushing the inference image

```bash
./build.sh
```

What the script does:
1. Sources `.env` so `AWS_REGION`, `AWS_ACCOUNT_ID`, and `ECR_REPO` are available.
2. Authenticates `docker` to ECR with a temporary token from `aws ecr get-login-password`.
3. Runs `docker buildx build --provenance=false --sbom=false --platform linux/amd64 ...`. Both flags are load-bearing: Lambda rejects OCI-format provenance manifests (which modern buildx emits by default), and the platform pin matches `architectures = ["x86_64"]` in the Terraform config.
4. Tags and pushes the image to ECR with the `:v1` tag.

## Deploying the AWS infrastructure

```bash
cd infrastructure
terraform init
terraform plan
terraform apply
```

`terraform apply` creates:
- IAM role + `AWSLambdaBasicExecutionRole` attachment for CloudWatch logs.
- Lambda function pointing at the image in ECR (2 GB memory, 30 s timeout, x86_64).
- API Gateway HTTP API with a `POST /predict` route and an auto-deploying `$default` stage.
- The `lambda:InvokeFunction` permission that lets API Gateway invoke the function.

Outputs include the invoke URL. That's what you `curl`.

## Testing the endpoint

```bash
B64=$(base64 -w0 path/to/test-image.jpg)
curl -X POST "$(terraform -chdir=infrastructure output -raw invoke_url)" \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$B64\"}"
```

Response on success:

```json
{"prediction": "PNEUMONIA"}
```

The first request after a fresh deploy or ~10 min idle is a **cold start**: torch import + model load runs once, roughly 10 s wall-clock. Subsequent requests hit the warm container and return in under a second.

CloudWatch logs are visible with:

```bash
aws logs tail /aws/lambda/pneumonia-inference --follow --region us-west-1
```

## What I learned

- **How to fine-tune a pretrained ResNet18** by swapping its final fully-connected layer for a 2-class head and training the whole network for ~20 epochs. The ImageNet pretraining gave the model a head start on edges and textures, so even a small medical-imaging dataset converged to a usable classifier far faster than training from scratch ever would.
- **`weights_only=True` on `torch.load`**: for a state-dict-only checkpoint, restricting deserialization to tensors is strictly safer than legacy `pickle.load` and silences the deprecation warning in PyTorch 2.4+.
- **Container Lambda is more nuanced than zip Lambda**: the image must be Docker manifest v2, *not* the OCI provenance index modern `docker buildx` emits by default. `--provenance=false --sbom=false` is what makes Lambda accept the image. The error message ("image manifest media type not supported") points nowhere obvious.
- **Lambda caches the image digest at deploy time**. Pushing a new `:latest` does not deploy a new version. Lambda has already pinned the digest. To roll out new code, you either call `aws lambda update-function-code --image-uri ...` or pin the digest in Terraform and re-apply.
- **The chicken-and-egg of bootstrapping ECR + Lambda in one Terraform run**: Lambda creation requires an image to already exist in the repository, but Terraform creates the (empty) repo in the same plan. The first deploy is genuinely two-stage: apply the repo, push an image, apply the rest.
- **IAM permissions boundaries are a ceiling, not a grant**: I had `AdministratorAccess` attached as a boundary with no identity-based policies and could do nothing. A boundary caps what an identity policy can effectively allow; it doesn't grant anything on its own.
- **IAM eventual consistency**: a fresh policy attachment takes 30 seconds to 2 minutes to propagate, and different services see it at different times. ECR and IAM accepted a new permission immediately; API Gateway didn't, so the same `terraform apply` partially succeeded and partially 403'd. Just retrying fixed it.
- **Why GET would not work for this endpoint**: GET requests have no body. Payloads go in the URL, capped at ~2 KB by browsers and ~10 KB by API Gateway. A base64-encoded chest X-ray is hundreds of KB. POST is the only honest verb here, regardless of how small the response is.
- **Docker build context is sealed**: `COPY ../something` is rejected outright. Either move files inside the build context or change the context (and add `.dockerignore` so `.venv/` and `infrastructure/.terraform/` aren't slurped into the build).
- **Why `terraform.tfstate` must never be committed**: this project references account IDs, ARNs, and image digests, all of which land in plaintext inside the state file.

## Next steps

- **Build my own ResNet18 from scratch** in a separate notebook (instead of using the pretrained one) and train it on the same dataset. The point isn't to beat the pretrained model (I won't, and that's the lesson), but to feel exactly how much transfer learning is doing.
- **Build a small frontend** (with AI's help) that lets a user upload an X-ray image, base64-encodes it client-side, posts it to the endpoint, and renders the prediction. Calling the API with a 500-char base64 blob in `curl` is a terrible demo.
- **Pin the image digest in Terraform** instead of using a `:v1` tag, so `terraform plan` shows exactly what will be deployed and a rollback is a one-line revert in `.tfvars`.
- **Add explicit CloudWatch log retention** (default is "never expire", which silently grows costs).
- **Move Terraform state to a remote backend** (S3 + DynamoDB locking). Right now state lives on a single laptop; the moment I share this repo without `.gitignore`, I'd commit ARNs and account metadata to GitHub.
- **Reconsider serverless** for the inference path entirely. For a real classification API, an always-warm container (ECS Fargate, App Runner, or even EC2) probably beats Lambda on both latency and cost past trivial traffic. Worth measuring rather than assuming.

## A note on AI usage

AI was used in this repository only to generate the `Dockerfile`, to review this README and fix grammatical errors, and to assist with debugging and explanations during development. The Terraform configuration, the `build.sh` script, the model training, and all architectural decisions are my own work.
