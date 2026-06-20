# RetailSense AWS infrastructure (plan §13).
# Cost-conscious defaults: ~$40-60/month. Run `terraform plan` first and
# review. Requires: AWS account, aws CLI configured, terraform >= 1.5.

terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.region
}

variable "region" { default = "ap-south-1" } # Mumbai — closest to stores
variable "db_password" { sensitive = true }

# ---------------------------------------------------------------- S3
resource "aws_s3_bucket" "artifacts" {
  bucket_prefix = "retailsense-artifacts-"
}

resource "aws_s3_bucket_lifecycle_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  rule {
    id     = "expire-old-logs"
    status = "Enabled"
    filter { prefix = "logs/" }
    expiration { days = 90 }
  }
}

# ---------------------------------------------------------------- ECR
resource "aws_ecr_repository" "api" {
  name                 = "retailsense-api"
  image_tag_mutability = "MUTABLE"
  force_delete         = true
}

# ---------------------------------------------------------------- RDS
resource "aws_db_instance" "main" {
  identifier        = "retailsense-db"
  engine            = "postgres"
  engine_version    = "16"
  instance_class    = "db.t3.micro"
  allocated_storage = 20
  db_name           = "retailsense"
  username          = "retailsense"
  password          = var.db_password
  skip_final_snapshot    = true
  publicly_accessible    = false
  vpc_security_group_ids = [aws_security_group.db.id]
  # NOTE: RDS doesn't ship TimescaleDB. Options:
  #  (a) plain Postgres on RDS (fine at single-store scale; indexes cover it)
  #  (b) Timescale Cloud free tier
  #  (c) self-host timescale/timescaledb container on the EC2/ECS node
  # DECISIONS.md discusses the tradeoff — default here is (a).
}

# ---------------------------------------------------------------- network
resource "aws_security_group" "api" {
  name_prefix = "retailsense-api-"
  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
  ingress { # MQTT from stores
    from_port   = 1883
    to_port     = 1883
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"] # production: restrict to store IPs + TLS (8883)
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "db" {
  name_prefix = "retailsense-db-"
  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.api.id]
  }
}

# ---------------------------------------------------------------- ECS
resource "aws_ecs_cluster" "main" {
  name = "retailsense"
}

resource "aws_ecs_task_definition" "api" {
  family                   = "retailsense-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  container_definitions = jsonencode([{
    name      = "api"
    image     = "${aws_ecr_repository.api.repository_url}:latest"
    essential = true
    portMappings = [{ containerPort = 8000 }]
    environment = [
      { name = "DATABASE_URL", value = "postgresql://retailsense:${var.db_password}@${aws_db_instance.main.address}:5432/retailsense" },
    ]
  }])
}

resource "aws_iam_role" "ecs_execution" {
  name_prefix = "retailsense-ecs-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_execution" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

output "ecr_url" { value = aws_ecr_repository.api.repository_url }
output "db_host" { value = aws_db_instance.main.address }
output "s3_bucket" { value = aws_s3_bucket.artifacts.bucket }
