/*
 * Standalone Vulkan 1.3 Microbenchmark for Qualcomm Adreno 623 (Mesa Turnip on VENTUNO Q).
 * Measures:
 *   1. Physical device limits, subgroup size, memory heaps & UMA large-allocation ceiling (up to 4 GiB)
 *   2. vkQueueSubmit + vkWaitForFences round-trip latency (us/submit)
 *   3. Pure DRAM read bandwidth (64 MiB coalesced uvec4 read, GB/s)
 *   4. Exact Qwen4 Q4_g64 affine GEMV/GEMM accuracy & throughput (B=1, 3, 16; 512x2048 & 2048x2048 & 4096x2048)
 */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vk_bench_shaders.h"

#define VK_CHECK(x) do { \
    VkResult _r = (x); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "VK ERROR %d at %s:%d (%s)\n", (int)_r, __FILE__, __LINE__, #x); \
        exit(1); \
    } \
} while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    VkDeviceSize size;
} vk_buf_t;

static int alloc_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                     VkDeviceSize size, VkBufferUsageFlags usage,
                     VkMemoryPropertyFlags mflags, vk_buf_t *out) {
    memset(out, 0, sizeof(*out));
    out->size = size;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, NULL, &out->buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, out->buf, &req);
    uint32_t mt = find_mem_type(mp, req.memoryTypeBits, mflags);
    if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out->buf, NULL); return -2; }

    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(dev, &ai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(dev, out->buf, NULL);
        return -3;
    }
    if (vkBindBufferMemory(dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        vkFreeMemory(dev, out->mem, NULL);
        vkDestroyBuffer(dev, out->buf, NULL);
        return -4;
    }
    if (mflags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (vkMapMemory(dev, out->mem, 0, size, 0, &out->mapped) != VK_SUCCESS) {
            vkFreeMemory(dev, out->mem, NULL);
            vkDestroyBuffer(dev, out->buf, NULL);
            return -5;
        }
    }
    return 0;
}

static void free_buf(VkDevice dev, vk_buf_t *b) {
    if (b->mapped) vkUnmapMemory(dev, b->mem);
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static void cpu_q4_g64_ref(const uint32_t *W, const uint16_t *S, const uint16_t *B,
                           const float *X, float *Y, uint32_t M, uint32_t K, uint32_t Bt) {
    uint32_t ng = K / 64u;
    for (uint32_t b = 0; b < Bt; b++) {
        const float *xb = X + (size_t)b * K;
        float *yb = Y + (size_t)b * M;
        for (uint32_t r = 0; r < M; r++) {
            const uint32_t *wr = W + (size_t)r * (K / 8u);
            const uint16_t *sr = S + (size_t)r * ng;
            const uint16_t *br = B + (size_t)r * ng;
            float acc = 0.0f;
            for (uint32_t g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
                float sw = 0.0f, sx = 0.0f;
                for (uint32_t w = 0; w < 8u; w++) {
                    uint32_t pk = wr[g * 8u + w];
                    uint32_t kk = g * 64u + w * 8u;
                    for (uint32_t n = 0; n < 8u; n++) {
                        float q = (float)((pk >> (n * 4u)) & 0xfu);
                        float xv = xb[kk + n];
                        sw += q * xv; sx += xv;
                    }
                }
                acc += sc * sw + bi * sx;
            }
            yb[r] = acc;
        }
    }
}

int main(void) {
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "adreno623_bench";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    VkPhysicalDevice devs[8];
    if (ndev > 8) ndev = 8;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, devs));

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props;
    for (uint32_t i = 0; i < ndev; i++) {
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = devs[i];
            break;
        }
    }
    if (phys == VK_NULL_HANDLE) {
        fprintf(stderr, "No hardware GPU found!\n");
        return 1;
    }

    VkPhysicalDeviceSubgroupProperties sg_props = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg_props };
    vkGetPhysicalDeviceProperties2(phys, &props2);

    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12 };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13 };
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    printf("[GPU] %s (API %u.%u.%u, vid=0x%x, did=0x%x)\n",
           props.deviceName,
           VK_API_VERSION_MAJOR(props.apiVersion),
           VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion),
           props.vendorID, props.deviceID);
    printf("[GPU] subgroupSize=%u maxWGInv=%u maxStorageBuf=%.1f MiB | fp16=%d int8=%d s8bit=%d idot=%d\n",
           sg_props.subgroupSize,
           props.limits.maxComputeWorkGroupInvocations,
           (double)props.limits.maxStorageBufferRange / (1024.0 * 1024.0),
           (int)f12.shaderFloat16, (int)f12.shaderInt8, (int)f12.storageBuffer8BitAccess,
           (int)f13.shaderIntegerDotProduct);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++) {
        printf("[MEM] heap[%u]: %.1f MiB flags=0x%x\n", h,
               (double)mp.memoryHeaps[h].size / (1024.0 * 1024.0), mp.memoryHeaps[h].flags);
    }
    for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
        printf("[MEM] type[%u]: heap=%u flags=0x%x (DEV=%d VIS=%d COH=%d CACHED=%d)\n",
               t, mp.memoryTypes[t].heapIndex, mp.memoryTypes[t].propertyFlags,
               !!(mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
               !!(mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
               !!(mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
               !!(mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
    }

    /* Find compute queue family */
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties qfp[16];
    if (nqf > 16) nqf = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfp);
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);

    /* 1. Large UMA Zero-Copy Allocation Probe (256 MiB chunks up to 4 GiB) */
    printf("\n=== 1. UMA HOST_VISIBLE|HOST_COHERENT Multi-Chunk Allocation Probe ===\n");
    vk_buf_t probe_chunks[16];
    int n_probe = 0;
    for (int c = 0; c < 16; c++) {
        if (alloc_buf(dev, &mp, 256ULL * 1024ULL * 1024ULL,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &probe_chunks[c]) == 0) {
            ((volatile uint32_t *)probe_chunks[c].mapped)[0] = 0x12345678u;
            n_probe++;
        } else {
            printf("  chunk %d (256 MiB) failed\n", c + 1);
            break;
        }
    }
    printf("  Mapped %d x 256 MiB = %.2f GiB zero-copy UMA GPU buffers!\n",
           n_probe, (double)n_probe * 0.25);
    for (int c = 0; c < n_probe; c++) free_buf(dev, &probe_chunks[c]);

    /* Command pool & fence */
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpci.queueFamilyIndex = qfi;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));

    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    /* Helper: create shader modules */
    VkShaderModule sm_bw, sm_q4;
    {
        VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        sci.codeSize = sizeof(spv_vk_bench_bw);
        sci.pCode = spv_vk_bench_bw;
        VK_CHECK(vkCreateShaderModule(dev, &sci, NULL, &sm_bw));
        sci.codeSize = sizeof(spv_vk_bench_q4);
        sci.pCode = spv_vk_bench_q4;
        VK_CHECK(vkCreateShaderModule(dev, &sci, NULL, &sm_q4));
    }

    /* Pipeline 1: Bandwidth & Submit Latency */
    VkDescriptorSetLayout dsl_bw;
    {
        VkDescriptorSetLayoutBinding b[2] = {
            { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        };
        VkDescriptorSetLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        ci.bindingCount = 2; ci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, NULL, &dsl_bw));
    }
    VkPipelineLayout pl_bw;
    {
        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) };
        VkPipelineLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        ci.setLayoutCount = 1; ci.pSetLayouts = &dsl_bw;
        ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &ci, NULL, &pl_bw));
    }
    VkPipeline pipe_bw;
    {
        VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm_bw;
        ci.stage.pName = "main";
        ci.layout = pl_bw;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe_bw));
    }

    /* Descriptor pool */
    VkDescriptorPool dpool;
    {
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32 };
        VkDescriptorPoolCreateInfo ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        ci.maxSets = 8; ci.poolSizeCount = 1; ci.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(dev, &ci, NULL, &dpool));
    }
    VkDescriptorSet ds_bw;
    {
        VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = dpool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl_bw;
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &ds_bw));
    }

    vk_buf_t b_in, b_out;
    const size_t BW_BYTES = 64ULL * 1024ULL * 1024ULL;
    VK_CHECK(alloc_buf(dev, &mp, BW_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &b_in));
    VK_CHECK(alloc_buf(dev, &mp, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &b_out));
    memset(b_in.mapped, 0x11, BW_BYTES);
    {
        VkDescriptorBufferInfo di[2] = { { b_in.buf, 0, BW_BYTES }, { b_out.buf, 0, 4096 } };
        VkWriteDescriptorSet ws[2] = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_bw, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &di[0], NULL },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_bw, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &di[1], NULL },
        };
        vkUpdateDescriptorSets(dev, 2, ws, 0, NULL);
    }

    /* 2. Empty/Tiny Dispatch Latency */
    printf("\n=== 2. vkQueueSubmit + Fence Round-Trip Latency ===\n");
    {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        uint32_t pc = 64u;
        for (int it = 0; it < 20; it++) {
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bw);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bw, 0, 1, &ds_bw, 0, NULL);
            vkCmdPushConstants(cmd, pl_bw, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, 1, 1, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        /* Pre-recorded reuse (best-case submit latency) */
        const int N_IT = 200;
        double t0 = now_s();
        for (int it = 0; it < N_IT; it++) {
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        double us = (now_s() - t0) * 1e6 / (double)N_IT;
        printf("  200x vkQueueSubmit+Wait (1 WG, pre-recorded): %.1f us/call\n", us);
    }

    /* 3. Pure DRAM Read Bandwidth (64 MiB) */
    printf("\n=== 3. Pure DRAM Read Bandwidth (64 MiB uvec4) ===\n");
    {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        uint32_t n_vec4 = (uint32_t)(BW_BYTES / 16u);
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bw);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bw, 0, 1, &ds_bw, 0, NULL);
        vkCmdPushConstants(cmd, pl_bw, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(n_vec4), &n_vec4);
        vkCmdDispatch(cmd, 1024, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        /* Warmup */
        for (int it = 0; it < 5; it++) {
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        const int N_IT = 30;
        double t0 = now_s();
        for (int it = 0; it < N_IT; it++) {
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        double ms = (now_s() - t0) * 1e3 / (double)N_IT;
        double gbps = ((double)BW_BYTES / 1e9) / (ms / 1e3);
        printf("  64 MiB read: %.2f ms -> %.2f GB/s (sink=0x%x)\n", ms, gbps, ((uint32_t *)b_out.mapped)[0]);
    }
    free_buf(dev, &b_in);
    free_buf(dev, &b_out);

    /* 4. Q4_g64 GEMV/GEMM Benchmark */
    printf("\n=== 4. Qwen4 Q4_g64 Affine GEMV/GEMM on Adreno 623 ===\n");
    VkDescriptorSetLayout dsl_q4;
    {
        VkDescriptorSetLayoutBinding b[5];
        for (uint32_t i = 0; i < 5; i++) {
            b[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
        }
        VkDescriptorSetLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        ci.bindingCount = 5; ci.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, NULL, &dsl_q4));
    }
    VkPipelineLayout pl_q4;
    {
        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 3 * sizeof(uint32_t) };
        VkPipelineLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        ci.setLayoutCount = 1; ci.pSetLayouts = &dsl_q4;
        ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &ci, NULL, &pl_q4));
    }
    VkPipeline pipe_q4;
    {
        VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm_q4;
        ci.stage.pName = "main";
        ci.layout = pl_q4;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe_q4));
    }
    VkDescriptorSet ds_q4;
    {
        VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = dpool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl_q4;
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &ds_q4));
    }

    const uint32_t MAX_M = 4096, MAX_K = 2048, MAX_B = 16;
    const size_t W_SZ = (size_t)MAX_M * (MAX_K / 2u);
    const size_t S_SZ = (size_t)MAX_M * (MAX_K / 64u) * 2u;
    const size_t X_SZ = (size_t)MAX_B * MAX_K * sizeof(float);
    const size_t Y_SZ = (size_t)MAX_B * MAX_M * sizeof(float);
    vk_buf_t bW, bS, bB, bX, bY;
    VkMemoryPropertyFlags uflags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VK_CHECK(alloc_buf(dev, &mp, W_SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uflags, &bW));
    VK_CHECK(alloc_buf(dev, &mp, S_SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uflags, &bS));
    VK_CHECK(alloc_buf(dev, &mp, S_SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uflags, &bB));
    VK_CHECK(alloc_buf(dev, &mp, X_SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uflags, &bX));
    VK_CHECK(alloc_buf(dev, &mp, Y_SZ, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uflags, &bY));

    uint32_t rng = 0x9e3779b9u;
    uint32_t *Wp = (uint32_t *)bW.mapped;
    for (size_t i = 0; i < W_SZ / 4; i++) { rng = rng * 1664525u + 1013904223u; Wp[i] = rng; }
    uint16_t *Sp = (uint16_t *)bS.mapped, *Bp = (uint16_t *)bB.mapped;
    for (size_t i = 0; i < S_SZ / 2; i++) {
        rng = rng * 1664525u + 1013904223u;
        Sp[i] = f32_to_bf16(0.01f + (float)(rng & 255u) * 0.0002f);
        Bp[i] = f32_to_bf16(-0.15f + (float)((rng >> 8) & 255u) * 0.001f);
    }
    float *Xp = (float *)bX.mapped;
    for (size_t i = 0; i < X_SZ / 4; i++) {
        rng = rng * 1664525u + 1013904223u;
        Xp[i] = ((float)(rng & 1023u) / 512.0f) - 1.0f;
    }

    {
        VkDescriptorBufferInfo di[5] = {
            { bW.buf, 0, W_SZ }, { bS.buf, 0, S_SZ }, { bB.buf, 0, S_SZ },
            { bX.buf, 0, X_SZ }, { bY.buf, 0, Y_SZ }
        };
        VkWriteDescriptorSet ws[5];
        for (uint32_t i = 0; i < 5; i++) {
            ws[i] = (VkWriteDescriptorSet){
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds_q4, i, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &di[i], NULL
            };
        }
        vkUpdateDescriptorSets(dev, 5, ws, 0, NULL);
    }

    struct { uint32_t M, K, Bt; const char *label; } cases[] = {
        {  512, 2048,  1, "1-proj 512x2048  B=1  (0.59 MB)" },
        {  512, 2048,  3, "1-proj 512x2048  B=3  (MTP K=2)" },
        { 1536, 2048,  1, "1-exp  1536x2048 B=1  (1.77 MB)" },
        { 1536, 2048,  3, "1-exp  1536x2048 B=3  (1.77 MB)" },
        { 2048, 2048,  1, "dense  2048x2048 B=1  (2.36 MB)" },
        { 2048, 2048, 16, "dense  2048x2048 B=16 (prefill)" },
        { 4096, 2048,  1, "large  4096x2048 B=1  (4.72 MB)" },
        { 4096, 2048,  3, "large  4096x2048 B=3  (4.72 MB)" },
        { 4096, 2048, 16, "large  4096x2048 B=16 (prefill)" },
    };

    float *y_ref = (float *)malloc(Y_SZ);
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t M = cases[ci].M, K = cases[ci].K, Bt = cases[ci].Bt;
        uint32_t pc[3] = { M, K, Bt };
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q4);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_q4, 0, 1, &ds_q4, 0, NULL);
        vkCmdPushConstants(cmd, pl_q4, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, M, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));

        for (int it = 0; it < 5; it++) {
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        const int N_IT = 30;
        double t0 = now_s();
        for (int it = 0; it < N_IT; it++) {
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
        double ms = (now_s() - t0) * 1e3 / (double)N_IT;
        double w_bytes = (double)M * ((double)K / 2.0 + ((double)K / 64.0) * 4.0);
        double gbps = (w_bytes / 1e9) / (ms / 1e3);
        double gmac = ((double)M * (double)K * (double)Bt / 1e9) / (ms / 1e3);

        /* Verify accuracy on first case & B=3 case */
        char acc_str[64] = "";
        if (ci <= 2) {
            cpu_q4_g64_ref(Wp, Sp, Bp, Xp, y_ref, M, K, Bt);
            const float *yg = (const float *)bY.mapped;
            double num = 0.0, den = 0.0, dot = 0.0, ng1 = 0.0;
            for (size_t i = 0; i < (size_t)Bt * M; i++) {
                double d = (double)yg[i] - (double)y_ref[i];
                num += d * d; den += (double)y_ref[i] * (double)y_ref[i];
                dot += (double)yg[i] * (double)y_ref[i]; ng1 += (double)yg[i] * (double)yg[i];
            }
            double rel = 100.0 * sqrt(num / (den + 1e-30));
            double cos = dot / (sqrt(ng1 * den) + 1e-30);
            snprintf(acc_str, sizeof(acc_str), " | rel=%.4f%% cos=%.6f", rel, cos);
        }
        printf("  %-32s: %6.3f ms | %5.2f GB/s | %5.2f GMAC/s%s\n",
               cases[ci].label, ms, gbps, gmac, acc_str);
    }

    free(y_ref);
    free_buf(dev, &bW); free_buf(dev, &bS); free_buf(dev, &bB); free_buf(dev, &bX); free_buf(dev, &bY);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipeline(dev, pipe_bw, NULL); vkDestroyPipeline(dev, pipe_q4, NULL);
    vkDestroyPipelineLayout(dev, pl_bw, NULL); vkDestroyPipelineLayout(dev, pl_q4, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl_bw, NULL); vkDestroyDescriptorSetLayout(dev, dsl_q4, NULL);
    vkDestroyShaderModule(dev, sm_bw, NULL); vkDestroyShaderModule(dev, sm_q4, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("\nVULKAN_ADRENO623_BENCH_OK\n");
    return 0;
}
