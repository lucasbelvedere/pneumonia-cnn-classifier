set -a          # auto-export every var that gets defined
source .env
set +a          # turn it off

# creates repo; needs to be commented out if repo already exists
# aws ecr create-repository \
#   --repository-name "$ECR_REPO" \
#   --region "$AWS_REGION"

aws ecr get-login-password --region "$AWS_REGION"\
  | docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID".dkr.ecr."$AWS_REGION".amazonaws.com

docker buildx build --platform linux/amd64 \
  --provenance=false --sbom=false \
  -f inference/Dockerfile \
  -t "$ECR_REPO":v1 .

docker tag "$ECR_REPO":v1 \
  "$AWS_ACCOUNT_ID".dkr.ecr."$AWS_REGION".amazonaws.com/"$ECR_REPO":v1

docker push "$AWS_ACCOUNT_ID".dkr.ecr."$AWS_REGION".amazonaws.com/"$ECR_REPO":v1