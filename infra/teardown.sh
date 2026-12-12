#!/usr/bin/env bash
# Remove everything launch.sh created, from the same local shell.
set -euo pipefail
REGION=us-east-1
NAME=weight-edits

IDS=$(aws ec2 describe-instances --region "$REGION" \
  --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$IDS" ]; then
  aws ec2 terminate-instances --region "$REGION" --instance-ids $IDS >/dev/null
  aws ec2 wait instance-terminated --region "$REGION" --instance-ids $IDS
fi
SG=$(aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-name,Values=$NAME-ssh" \
  --query 'SecurityGroups[0].GroupId' --output text)
[ "$SG" != "None" ] && aws ec2 delete-security-group --region "$REGION" --group-id "$SG" || true
aws ec2 delete-key-pair --region "$REGION" --key-name "$NAME" || true
rm -f "$HOME/.ssh/$NAME.pem"
aws iam remove-role-from-instance-profile --instance-profile-name "$NAME-ec2" --role-name "$NAME-ec2" || true
aws iam delete-instance-profile --instance-profile-name "$NAME-ec2" || true
aws iam delete-role-policy --role-name "$NAME-ec2" --policy-name bedrock-editor-only || true
aws iam delete-role --role-name "$NAME-ec2" || true
echo "removed"
