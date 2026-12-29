export PATH=$PATH:/usr/lib/wsl/lib
./w.sh python -u test_gentle.py old
sleep 20
GENTLE=1 ./w.sh python -u test_gentle.py g1
