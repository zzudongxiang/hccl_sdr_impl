#ifndef __HCCL_REDUCESCATTERV_ROOTINFO_TEST_H_
#define __HCCL_REDUCESCATTERV_ROOTINFO_TEST_H_
#include <math.h>
#include "hccl_check_common.h"
#include "hccl_opbase_rootinfo_base.h"
#include "hccl_test_common.h"
#include "mpi.h"
namespace hccl {
HcclTest *init_opbase_ptr(HcclTest *opbase);
void delete_opbase_ptr(HcclTest *opbase);
#define REDUCESCATTERV_SUM_MAX_RANKSIZE(HcclDataType) \
    int64_t(sqrt(((int64_t(1) << int(HcclDataTypePrecision::CONCAT(HcclDataType, ))) - 1)))
#define REDUCESCATTERV_SUM_RESULE_OVERFLOW(rank_size, HcclDataType) \
    bool(int64_t(rank_size) > REDUCESCATTERV_SUM_MAX_RANKSIZE(HcclDataType))

class HcclOpBaseReducescatterVTest : public HcclOpBaseTest {
   public:
    HcclOpBaseReducescatterVTest();
    virtual ~HcclOpBaseReducescatterVTest();

    virtual int hccl_op_base_test() override;
    void is_data_overflow() override;

   protected:
    size_t init_malloc_Ksize_by_data() override;
    void init_send_recv_size_by_data(size_t &send_bytes, size_t &recv_bytes) override;

   private:
    virtual int init_buf_val() override;
    virtual int check_buf_result() override;
    void cal_execution_time(float time);
    void malloc_send_buf();
    void free_send_buf();
    unsigned long long *send_counts;
    unsigned long long *send_disp;
};
}  // namespace hccl
#endif