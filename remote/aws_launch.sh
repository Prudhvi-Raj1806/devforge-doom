#!/bin/bash
# Launch N Ubuntu 24.04 instances that self-terminate at 23:50 UTC (05:20 IST).
#   bash remote/aws_launch.sh <region> <instance-type> <count> [spot]
set -e
A=/opt/homebrew/bin/aws; R=$1; T=$2; N=${3:-1}; MARKET=${4:-}
KEY=doom-key; SG=doom-ssh
$A ec2 describe-key-pairs --region $R --key-names $KEY >/dev/null 2>&1 || \
  $A ec2 import-key-pair --region $R --key-name $KEY --public-key-material fileb://$HOME/.ssh/doom_amd.pub >/dev/null
SGID=$($A ec2 describe-security-groups --region $R --group-names $SG --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ -z "$SGID" ] || [ "$SGID" = None ]; then
  SGID=$($A ec2 create-security-group --region $R --group-name $SG --description "doom ssh" --query GroupId --output text)
  $A ec2 authorize-security-group-ingress --region $R --group-id $SGID --protocol tcp --port 22 --cidr "$(curl -s https://checkip.amazonaws.com)/32" >/dev/null
fi
AMI=$($A ssm get-parameter --region $R --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)
UD=$(printf '#!/bin/bash\nshutdown -h 23:50\n' | base64)
SPOT=""; [ "$MARKET" = spot ] && SPOT='--instance-market-options MarketType=spot'
$A ec2 run-instances --region $R --image-id $AMI --instance-type $T --count $N --key-name $KEY --security-group-ids $SGID \
  --instance-initiated-shutdown-behavior terminate --user-data "$UD" $SPOT \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=20,VolumeType=gp3,DeleteOnTermination=true}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=doom-train},{Key=project,Value=doom}]" \
  --query 'Instances[].InstanceId' --output text
