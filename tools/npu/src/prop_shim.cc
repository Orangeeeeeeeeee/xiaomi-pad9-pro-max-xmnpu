// Minimal interposition for bionic property_get / __system_property_get so
// Vivante libGAL and friends can be exercised under qemu-user without a
// running Android property service.
#include <cstdio>
#include <cstring>
extern "C" int property_get(const char *key, char *value, const char *default_value) {
    const char *v = nullptr;
    if (key && (strcmp(key, "VIV_GPU_FILE") == 0 || strcmp(key, "vendor.VIV_GPU_FILE") == 0))
        v = "/vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config";
    fprintf(stderr, "[prop] %s -> %s\n", key ? key : "(null)", v ? v : "(none)");
    if (!v) {
        if (default_value && default_value[0]) { strcpy(value, default_value); return (int)strlen(value); }
        value[0] = 0; return 0;
    }
    strcpy(value, v); return (int)strlen(v);
}
extern "C" int __system_property_get(const char *name, char *value) {
    return property_get(name, value, "");
}
