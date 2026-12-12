#!/usr/bin/env bash
# Launch one GPU instance for the weight-edits runs, from a local shell with the AWS CLI.
#
# Creates: an IAM role that can only call the chosen Bedrock editor model, a key pair,
# a security group that allows SSH from this machine's public IP only, and one
# g6.2xlarge on the AWS Deep Learning Base GPU AMI with a 150 GB gp3 disk. The
# instance powers itself off after MAX_HOURS as a cost guard.
set -euo pipefail

REGION=us-east-1
EDITOR_MODEL=${EDITOR_MODEL:-deepseek.v3.2}      # any Bedrock model id that supports tool use in Converse
INSTANCE_TYPE=${INSTANCE_TYPE:-g6.2xlarge}       # 1x L4 24 GB, 8 vCPU, 32 GB RAM
MAX_HOURS=${MAX_HOURS:-12}
NAME=weight-edits
KEY_FILE=${KEY_FILE:-$HOME/.ssh/$NAME.pem}
TMP=$(mktemp -d)
# The AWS CLI on Windows (Git Bash) needs a Windows path in file:// arguments.
TMPF=$TMP; command -v cygpath >/dev/null && TMPF=$(cygpath -m "$TMP")

cat > "$TMP/trust.json" <<'EOF'
{"Version": "2012-10-17",
 "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
EOF
cat > "$TMP/bedrock.json" <<EOF
{"Version": "2012-10-17",
 "Statement": [{"Effect": "Allow",
   "Action": ["bedrock:InvokeModel"],
   "Resource": ["arn:aws:bedrock:${REGION}::foundation-model/${EDITOR_MODEL}"]}]}
EOF

# Each resource is created only if missing, so the script can be re-run after a failed launch.
if ! aws iam get-role --role-name "$NAME-ec2" >/dev/null 2>&1; then
  aws iam create-role --role-name "$NAME-ec2" --assume-role-policy-document "file://$TMPF/trust.json" >/dev/null
fi
aws iam put-role-policy --role-name "$NAME-ec2" --policy-name bedrock-editor-only --policy-document "file://$TMPF/bedrock.json"
if ! aws iam get-instance-profile --instance-profile-name "$NAME-ec2" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$NAME-ec2" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$NAME-ec2" --role-name "$NAME-ec2"
fi

if [ ! -s "$KEY_FILE" ]; then
  mkdir -p "$(dirname "$KEY_FILE")"
  aws ec2 delete-key-pair --region "$REGION" --key-name "$NAME" >/dev/null 2>&1 || true
  aws ec2 create-key-pair --region "$REGION" --key-name "$NAME" --key-type ed25519 \
    --query KeyMaterial --output text | tr -d '\r' > "$KEY_FILE"   # the Windows CLI writes CRLF, which ssh rejects
  chmod 600 "$KEY_FILE"
fi

MY_IP=$(curl -s https://checkip.amazonaws.com)
VPC=$(aws ec2 describe-vpcs --region "$REGION" --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-name,Values=$NAME-ssh" "Name=vpc-id,Values=$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --region "$REGION" --group-name "$NAME-ssh" --vpc-id "$VPC" \
    --description "SSH from one address for weight-edits" --query GroupId --output text)
fi
aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG" --protocol tcp --port 22 \
  --cidr "$MY_IP/32" >/dev/null 2>&1 || true

AMI=$(aws ec2 describe-images --region "$REGION" --owners amazon \
  --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" "Name=state,Values=available" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)

# Default-VPC subnets in the zones that offer this instance type; tried in turn when one is out of capacity.
ZONES=$(aws ec2 describe-instance-type-offerings --region "$REGION" --location-type availability-zone \
  --filters "Name=instance-type,Values=$INSTANCE_TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
SUBNETS=$(aws ec2 describe-subnets --region "$REGION" --filters "Name=vpc-id,Values=$VPC" "Name=default-for-az,Values=true" \
  "Name=availability-zone,Values=$(echo $ZONES | tr ' ' ',')" --query 'Subnets[].SubnetId' --output text)

cat > "$TMP/user-data.sh" <<EOF
#!/bin/bash
shutdown -h +$((MAX_HOURS * 60))
EOF

sleep 10   # instance profiles take a moment to become usable
ID=""
for SUBNET in $SUBNETS; do
  if ID=$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
      --key-name "$NAME" --security-group-ids "$SG" --subnet-id "$SUBNET" \
      --iam-instance-profile Name="$NAME-ec2" \
      --instance-initiated-shutdown-behavior stop \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":150,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
      --metadata-options HttpTokens=required \
      --user-data "file://$TMPF/user-data.sh" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
      --query 'Instances[0].InstanceId' --output text 2>"$TMP/err"); then
    break
  fi
  echo "no capacity in $SUBNET: $(tail -1 "$TMP/err")"
  ID=""
done
[ -n "$ID" ] || { echo "no zone had capacity for $INSTANCE_TYPE; try again later"; exit 1; }
aws ec2 wait instance-running --region "$REGION" --instance-ids "$ID"
HOST=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicDnsName' --output text)
echo "instance $ID"
echo "copy code (run in the folder that holds weight-edits): tar --exclude=.venv --exclude=__pycache__ -czf - weight-edits | ssh -i $KEY_FILE ubuntu@$HOST tar -xzf -"
echo "shell:     ssh -i $KEY_FILE ubuntu@$HOST"
