#ifndef __HCCL_SCATTER_ROOTINFO_TEST_H_
#define __HCCL_SCATTER_ROOTINFO_TEST_H_
#include "hccl_check_common.h"
#include "hccl_opbase_rootinfo_base.h"
#include "hccl_test_common.h"
#include "mpi.h"
namespace hccl {
HcclTest* init_opbase_ptr(HcclTest* opbase);
void delete_opbase_ptr(HcclTest* opbase);

class HcclOpBaseScatterTest : public HcclOpBaseTest {
   public:
    HcclOpBaseScatterTest();
    virtual ~HcclOpBaseScatterTest();

    virtual int hccl_op_base_test() override;

   protected:
    size_t init_malloc_Ksize_by_data() override;
    void init_send_recv_size_by_data(size_t& send_bytes, size_t& recv_bytes) override;

   private:
    virtual int init_buf_val() override;
    virtual int check_buf_result() override;
    void cal_execution_time(float time);
};
}  // namespace hccl
#endif