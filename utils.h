// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#pragma once

#include <string.h>
#include <stdio.h>
#include <vector>
#include "defs.h"

#ifdef _WIN32

	#include <Windows.h>
	#include <process.h>
	#include <intrin.h>

	#define CSHANDLER		CRITICAL_SECTION
	#define INIT_CS(cs)     InitializeCriticalSection((cs))
	#define DELETE_CS(cs)   DeleteCriticalSection((cs))
	#define LOCK_CS(cs)     EnterCriticalSection((cs))
	#define TRY_LOCK_CS(cs)
	#define UNLOCK_CS(cs)   LeaveCriticalSection((cs))

	#define HHANDLER		HANDLE

#else
	#include <math.h>
	#include <pthread.h>
	#include <unistd.h>
	#include <x86intrin.h>
	#define DWORD           u32
	#define CSHANDLER		pthread_mutex_t
	#define INIT_CS(cs)		{pthread_mutexattr_t attr; pthread_mutexattr_init(&attr); pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE); pthread_mutex_init((cs), &attr);}
	#define DELETE_CS(cs)	pthread_mutex_destroy((cs))
	#define LOCK_CS(cs)		pthread_mutex_lock((cs))
	#define UNLOCK_CS(cs)	pthread_mutex_unlock((cs))
	#define HHANDLER		pthread_t

	u64 GetTickCount64();
	static inline void Sleep(int x) { usleep(x * 1000); }
	static inline void _BitScanReverse64(u32* index, u64 msk)
	{
		*index = 63 - __builtin_clzll(msk);
	}
	static inline void _BitScanForward64(u32* index, u64 msk)
	{
		*index = __builtin_ffsll(msk) - 1;
	}
	typedef __uint128_t uint128_t;
	static inline u64 _umul128(u64 m1, u64 m2, u64* hi)
	{
		uint128_t ab = (uint128_t)m1 * m2;
		*hi = (u64)(ab >> 64);
		return (u64)ab;
	}
	static inline u64 __shiftright128(u64 LowPart, u64 HighPart, u8 Shift)
	{
		u64 ret;
		__asm__ ("shrd {%[Shift],%[HighPart],%[LowPart]|%[LowPart], %[HighPart], %[Shift]}"
			: [ret] "=r" (ret)
			: [LowPart] "0" (LowPart), [HighPart] "r" (HighPart), [Shift] "Jc" (Shift)
			: "cc");
		return ret;
	}
	static inline u64 __shiftleft128(u64 LowPart, u64 HighPart, u8 Shift)
	{
		u64 ret;
		__asm__ ("shld {%[Shift],%[LowPart],%[HighPart]|%[HighPart], %[LowPart], %[Shift]}"
			: [ret] "=r" (ret)
			: [LowPart] "r" (LowPart), [HighPart] "0" (HighPart), [Shift] "Jc" (Shift)
			: "cc");
		return ret;
	}
#endif

#if defined(_MSC_VER)
	#include <xmmintrin.h>
	#define RC_PREFETCH_T0(addr) _mm_prefetch((const char*)(addr), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
	#define RC_PREFETCH_T0(addr) __builtin_prefetch((addr), 0, 3)
#else
	#define RC_PREFETCH_T0(addr) ((void)(addr))
#endif

class CriticalSection
{
private:
	CSHANDLER cs_body;
public:
	CriticalSection() { INIT_CS(&cs_body); };
	~CriticalSection() { DELETE_CS(&cs_body); };

	void Enter() { LOCK_CS(&cs_body); };
	void Leave() { UNLOCK_CS(&cs_body); };
};

#include <stdint.h>
#define TLIST_INLINE_CAP	(sizeof(uintptr_t) / sizeof(u32))

#pragma pack(push, 1)
struct TListRec
{
	u16 cnt;
	u16 capacity; // 0 means inline storage in inline_data (up to TLIST_INLINE_CAP elements)
	union
	{
		u32* data;
		u32 inline_data[TLIST_INLINE_CAP];
	};
};
#pragma pack(pop)

class MemPool
{
private:
	std::vector <void*> pages;
	u32 pnt;
public:
	MemPool();
	~MemPool();
	void Clear();
	void* AllocRec(u32* cmp_ptr);
	inline void* GetRecPtr(u32 cmp_ptr) const
	{
		u32 page_ind = cmp_ptr >> 12;
		u32 rec_ind = cmp_ptr & 4095u;
		return (u8*)pages[page_ind] + (rec_ind << 5);
	}
};

class TFastBase
{
private:
	MemPool mps[256];
	TListRec lists[256][256][256];
	u64 totalBlocks;
	int lower_bound(const TListRec* list, int mps_ind, const u8* data);
public:
	u8 Header[256];

	TFastBase();
	~TFastBase();
	void Clear();
	u8* AddDataBlock(u8* data, int pos = -1);
	u8* FindDataBlock(u8* data);
	u8* FindOrAddDataBlock(u8* data);
	u64 GetBlockCnt();
	bool LoadFromFile(char* fn);
	bool SaveToFile(char* fn);
	bool SaveTamesToFile(char* fn, u64 max_blocks = 0, u64* out_saved = NULL, u64* out_merged = NULL, u32* out_max_weight = NULL);

	inline void PrefetchBucket(const u8* data) const
	{
		RC_PREFETCH_T0(&lists[data[0]][data[1]][data[2]]);
	}
	inline void PrefetchBucketData(const u8* data) const
	{
		const TListRec* list = &lists[data[0]][data[1]][data[2]];
		if (list->cnt)
		{
			if (list->capacity)
				RC_PREFETCH_T0(list->data);
			else
				RC_PREFETCH_T0(mps[data[0]].GetRecPtr(list->inline_data[list->cnt >> 1]));
		}
	}
};

bool IsFileExist(char* fn);
int GetExeDir(char* out_dir, int out_dir_size);
