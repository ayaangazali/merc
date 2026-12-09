#include <dispatch/dispatch.h>
#include <unistd.h>

int batch_pread(int fd, long n, const long *off, const long *len, char *const *dst) {
    __block int bad = 0;
    dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        long done = 0;
        while (done < len[i]) {
            ssize_t r = pread(fd, dst[i] + done, (size_t)(len[i] - done), off[i] + done);
            if (r <= 0) {
                bad = 1;
                return;
            }
            done += r;
        }
    });
    return bad;
}
