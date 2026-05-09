data "aws_ecr_repository" "inference" {
  name = "pneumonia-classifier"
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda_exec" {
  name               = "pneumonia-inference-lambda-exec"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

resource "aws_iam_role_policy_attachment" "lambda_basic" {
  role       = aws_iam_role.lambda_exec.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_lambda_function" "inference" {
  function_name = "pneumonia-inference"
  role          = aws_iam_role.lambda_exec.arn
  package_type  = "Image"
  image_uri     = "${data.aws_ecr_repository.inference.repository_url}:v1"

  # torch + model load needs headroom; CPU scales with memory.
  memory_size = 2048
  timeout     = 30

  architectures = ["x86_64"]
}

resource "aws_apigatewayv2_api" "inference" {
  name          = "pneumonia-inference"
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "inference" {
  api_id                 = aws_apigatewayv2_api.inference.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.inference.invoke_arn
  payload_format_version = "2.0"
}

resource "aws_apigatewayv2_route" "predict" {
  api_id    = aws_apigatewayv2_api.inference.id
  route_key = "POST /predict"
  target    = "integrations/${aws_apigatewayv2_integration.inference.id}"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.inference.id
  name        = "$default"
  auto_deploy = true
}

resource "aws_lambda_permission" "apigw" {
  statement_id  = "AllowAPIGatewayInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.inference.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.inference.execution_arn}/*/*"
}

output "ecr_repository_url" {
  value = data.aws_ecr_repository.inference.repository_url
}

output "invoke_url" {
  value = "${aws_apigatewayv2_api.inference.api_endpoint}/predict"
}
