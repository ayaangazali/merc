#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static int read_one(int fd, long len, long off, char *dst) {
    long done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, (size_t)(len - done), off + done);
        if (r <= 0)
            return 1;
        done += r;
    }
    return 0;
}

int batch_pread(int fd, long n, const long *off, const long *len, char *const *dst) {
#ifdef __APPLE__
    __block int bad = 0;
    dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        if (read_one(fd, len[i], off[i], dst[i]))
            bad = 1;
    });
    return bad;
#else
    int bad = 0;
#pragma omp parallel for reduction(| : bad) schedule(dynamic)
    for (long i = 0; i < n; i++)
        bad |= read_one(fd, len[i], off[i], dst[i]);
    return bad;
#endif
}
