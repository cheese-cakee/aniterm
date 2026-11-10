aniterm/_ansi.so: csrc/ansi.c
	gcc -O2 -Wall -Wextra -shared -fPIC -o $@ $<
