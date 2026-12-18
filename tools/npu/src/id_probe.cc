#include <cstdio>
#include <cstdint>
#include <cstring>
struct ChipIdentityEx { uint32_t model, rev, product, customer, eco, reserved; uint64_t flags; };
extern "C" int gcoHAL_QueryChipIdentityEx(void*, uint32_t, ChipIdentityEx*);
int main(){
    fprintf(stderr, "id_probe start\n");
    ChipIdentityEx id{}; int st = gcoHAL_QueryChipIdentityEx(nullptr, sizeof(id), &id);
    printf("st=%d model=0x%x rev=0x%x prod=0x%x eco=0x%x cust=0x%x\n", st, id.model, id.rev, id.product, id.eco, id.customer);
    return 0;
}
