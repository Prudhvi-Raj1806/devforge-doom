#!/bin/bash
# Launch 1 on-demand + 1 spot 4-vCPU box per region (8-vCPU in us-west-2), deploy bundle, start a varied polish run.
cd "$(dirname "$0")/.."
A=/opt/homebrew/bin/aws
REGIONS="us-east-2 us-west-2 us-west-1 eu-west-1 eu-central-1 eu-west-2 ap-southeast-1 ap-northeast-1 ca-central-1 eu-north-1 ap-southeast-2"
launch_one(){ r=$1; size=$2; market=$3
  for fam in c7a c6a c7i c6i c5; do
    id=$(bash remote/aws_launch.sh $r $fam.$size 1 $market 2>/dev/null) && [ -n "$id" ] && { echo "$r $id $fam.$size $market"; return; }
  done; echo "$r FAILED $size $market" >&2; }
for r in $REGIONS; do
  size=xlarge; [ $r = us-west-2 ] && size=2xlarge
  launch_one $r $size "" ; launch_one $r xlarge spot
done > logs/aws_fleet_ids.txt 2> logs/aws_fleet_err.txt
cat logs/aws_fleet_ids.txt; cat logs/aws_fleet_err.txt
sleep 60
> logs/aws_fleet_hosts.txt
while read r id t m; do
  ip=$($A ec2 describe-instances --region $r --instance-ids $id --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  echo "$r $id $ip $t $m" >> logs/aws_fleet_hosts.txt
done < logs/aws_fleet_ids.txt
VARS=("--init remote/init.pt --lr 1e-4 --entropy 0.002 --entropy-end 0.001" "--init remote/init.pt --lr 7e-5 --entropy 0.002 --entropy-end 0.001" "--init remote/init.pt --lr 5e-5 --entropy 0.0015 --entropy-end 0.001")
S="-i $HOME/.ssh/doom_amd -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
n=0
while read r id ip t m; do
  init=checkpoints/pool/r11_1m.pt; [ $((n % 2)) = 1 ] && init=checkpoints/r9_b.pt
  v="${VARS[$((n % 3))]} --seed $((7000 + n * 101))"
  ( for i in 1 2 3 4 5 6 8 9 10; do ssh $S ubuntu@$ip true 2>/dev/null && break; sleep 15; done
    scp -q $S ../doom_bundle.tgz remote/aws_go.sh ubuntu@$ip:~/ && scp -q $S $init ubuntu@$ip:~/init.pt &&
    ssh $S ubuntu@$ip "setsid nohup bash ~/aws_go.sh \"$v\" > ~/go.log 2>&1 < /dev/null &" && echo "deployed $r $ip init=$(basename $init) $v" ) &
  n=$((n + 1))
done < logs/aws_fleet_hosts.txt
wait
awk '{print $1, $2, $3}' logs/aws_fleet_hosts.txt >> remote/aws_hosts.txt
echo FLEET_DONE
