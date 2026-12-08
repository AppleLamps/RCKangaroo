// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC

#include "CallCubin.h"
#include <stdio.h>
#pragma comment(lib, "cuda.lib")
#pragma warning(disable : 4996)

TCubinCall::TCubinCall()
{
	cuModule = NULL;
}

TCubinCall::~TCubinCall()
{
	Unload();
}

void TCubinCall::Unload()
{
	if (cuModule)
	{
		::cuModuleUnload(cuModule);
		cuModule = NULL;
	}
}

bool TCubinCall::LoadCubin(const char* fn)
{
	Unload();
	CUresult res = ::cuModuleLoad(&cuModule, fn);
	if (res != CUDA_SUCCESS)
	{
		printf("srv cuModuleLoad Error: %d\n", res);
		return false;
	}
	return true;
}

bool TCubinCall::PrepareKernel(const char* kernel_name, int sharedSize, CUfunction* outFunc)
{
	CUfunction f = NULL;
	CUresult res = ::cuModuleGetFunction(&f, cuModule, kernel_name);
	if (res != CUDA_SUCCESS)
	{
		printf("cuModuleGetFunction(%s) failed, err %d\r\n", kernel_name, res);
		return false;
	}

	CUresult err = ::cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sharedSize);
	if (err != CUDA_SUCCESS)
	{
		printf("cuFuncSetAttribute(%s) failed, err %d\r\n", kernel_name, err);
		return false;
	}

	*outFunc = f;
	return true;
}

bool TCubinCall::LaunchKernel(CUfunction f, int blockCnt, int blockSize, int sharedSize, cudaStream_t stream, void* kernel_param_ptr)
{
	void* args[1] = { kernel_param_ptr };
	CUresult res = ::cuLaunchKernel(f, (unsigned int)blockCnt, 1, 1, (unsigned int)blockSize, 1, 1, (unsigned int)sharedSize, stream, args, NULL);
	if (res != CUDA_SUCCESS)
	{
		printf("cuLaunchKernel failed, err %d\r\n", res);
		return false;
	}
	return true;
}

bool TCubinCall::CallKernel(TCallKernelParams params)
{
	CUfunction f = NULL;
	if (!PrepareKernel(params.kernel_name, params.sharedSize, &f))
		return false;
	return LaunchKernel(f, params.blockCnt, params.blockSize, params.sharedSize, params.stream, params.kernel_param_ptr);
}

bool TCubinCall::CopyToSymbol(const char* sym_name, void* data, int size)
{
	CUdeviceptr dptr = 0;
	size_t symBytes = 0;
	CUresult res = cuModuleGetGlobal(&dptr, &symBytes, cuModule, sym_name);
	if (res != CUDA_SUCCESS)
	{
		printf("cuModuleGetGlobal failed, err %d\r\n", res);
		return false;
	}

	res = cuMemcpyHtoD(dptr, data, size);
	if (res != CUDA_SUCCESS)
	{
		printf("cuMemcpyHtoD failed, err %d\r\n", res);
		return false;
	}

	return true;
}