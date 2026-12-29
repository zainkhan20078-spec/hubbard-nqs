export PATH=$PATH:/usr/lib/wsl/lib
./w.sh python -u test_gentle2.py 512
./w.sh python -u test_gentle2.py 256
GENTLE=1 GENTLE_CHUNK=512 ./w.sh python -u test_gentle2.py 512
GENTLE=1 ./w.sh python -u test_gentle2.py 256
