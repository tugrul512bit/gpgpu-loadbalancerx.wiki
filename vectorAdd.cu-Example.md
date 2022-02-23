Requires 3 GPUs to work. Here, devices with more async-copy-engines tend to get more grains because C=A+B operation is bandwidth bottlenecked. For more compute-to-data ratio algorithms, devices with more pipelines get more grains.

```C++
/**
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

/**
 * Vector addition: C = A + B.
 *
 * This sample is a very basic sample that implements element by element
 * vector addition. It is the same as the sample illustrating Chapter 2
 * of the programming guide with some additions like error checking.
 */

#include <stdio.h>

// For the CUDA runtime routines (prefixed with "cuda_")
#include <cuda_runtime.h>

#include <helper_cuda.h>

// for load balancing between 3 different GPUs
#include "LoadBalancerX.h"

/**
 * CUDA Kernel Device code
 *
 * Computes the vector addition of A and B into C. The 3 vectors have the same
 * number of elements numElements.
 */
__global__ void
vectorAdd(const float * A,
   const float * B, float * C, int numElements) {
   int i = blockDim.x * blockIdx.x + threadIdx.x;

   if (i < numElements) {
      C[i] = A[i] + B[i];
   }
}

#include<iostream>

#include<map>

int
main(void) {

   int numElements = 50000;
   int numElementsPerGrain = 1000;
   size_t size = numElements * sizeof(float);

   float * h_A = (float * ) malloc(size);
   float * h_B = (float * ) malloc(size);
   float * h_C = (float * ) malloc(size);

   for (int i = 0; i < numElements; ++i) {
      h_A[i] = rand() / (float) RAND_MAX;
      h_B[i] = rand() / (float) RAND_MAX;
   }

   /*
     * default tutorial vecAdd logic

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);


    int threadsPerBlock = 256;
    int blocksPerGrid =(numElements + threadsPerBlock - 1) / threadsPerBlock;

    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    cudaGetLastError();


    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
	*/

   /* load-balanced 3-GPU version setup */
   class GrainState {
      public:
         int offset;
         int range;
         std::map < int, float * > d_A;
         std::map < int, float * > d_B;
         std::map < int, float * > d_C;

         // free any per-device allocations made in the load-balancing (some grains may not allocate in all devices if they stay in 1 gpu)
         ~GrainState() {
            for (auto a: d_A)
               cudaFree(a.second);
            for (auto b: d_B)
               cudaFree(b.second);
            for (auto c: d_C)
               cudaFree(c.second);
         }
   };

   class DeviceState {
      public:
         int gpuId;
   };

   LoadBalanceLib::LoadBalancerX < DeviceState, GrainState > lb;
   lb.addDevice(LoadBalanceLib::ComputeDevice < DeviceState > ({
      0
   })); // 1st cuda gpu in computer
   lb.addDevice(LoadBalanceLib::ComputeDevice < DeviceState > ({
      1
   })); // 2nd cuda gpu in computer
   lb.addDevice(LoadBalanceLib::ComputeDevice < DeviceState > ({
      2
   })); // 3rd cuda gpu in computer

   for (int i = 0; i < numElements; i += numElementsPerGrain) {
      lb.addWork(LoadBalanceLib::GrainOfWork < DeviceState, GrainState > (
         [ & , i](DeviceState gpu, GrainState & grain) {
            cudaSetDevice(gpu.gpuId);
            cudaMalloc((void ** ) & grain.d_A[gpu.gpuId], numElementsPerGrain * sizeof(float));
            cudaMalloc((void ** ) & grain.d_B[gpu.gpuId], numElementsPerGrain * sizeof(float));
            cudaMalloc((void ** ) & grain.d_C[gpu.gpuId], numElementsPerGrain * sizeof(float));
         },
         [ & , i](DeviceState gpu, GrainState & grain) {
            cudaSetDevice(gpu.gpuId); // load-balancer can send this grain to any gpu, so use it
            cudaMemcpyAsync(grain.d_A[gpu.gpuId], h_A + i, numElementsPerGrain * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpyAsync(grain.d_B[gpu.gpuId], h_B + i, numElementsPerGrain * sizeof(float), cudaMemcpyHostToDevice);
         },
         [ & , i](DeviceState gpu, GrainState & grain) {
            int threadsPerBlock = numElementsPerGrain;
            int blocksPerGrid = 1;
            vectorAdd << < blocksPerGrid, threadsPerBlock >>> (grain.d_A[gpu.gpuId], grain.d_B[gpu.gpuId], grain.d_C[gpu.gpuId], numElements - i);
         },
         [ & , i](DeviceState gpu, GrainState & grain) {
            cudaMemcpyAsync(h_C + i, grain.d_C[gpu.gpuId], numElementsPerGrain * sizeof(float), cudaMemcpyDeviceToHost);
         },
         [ & , i](DeviceState gpu, GrainState & grain) {
            cudaDeviceSynchronize();
         }
      ));
   }

   /* load-balance setup end*/

   // run 100 times
   for (int i = 0; i < 100; i++) {
      size_t nanoseconds = lb.run();
    	auto vec = lb.getRelativePerformancesOfDevices();
    	for(auto v:vec)
    		std::cout<<v<<" ";
    	std::cout<<std::endl;
    	std::cout<<nanoseconds<<"ns"<<std::endl;
   }

   for (int i = 0; i < numElements; ++i) {
      if (fabs(h_A[i] + h_B[i] - h_C[i]) > 1e-5) {
         for (int j = i - 5; j < i + 5; ++j) {
            std::cout << h_A[j] << ":" << h_B[j] << ":" << h_C[j] << std::endl;
         }
         fprintf(stderr, "Result verification failed at element %d!\n", i);
         exit(EXIT_FAILURE);
      }
   }

   printf("Test PASSED\n");

   free(h_A);
   free(h_B);
   free(h_C);

   return 0;
}
```