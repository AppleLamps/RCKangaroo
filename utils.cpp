// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include "utils.h"
#include <stdlib.h>
#include <wchar.h>

#ifdef _WIN32

#else

u64 GetTickCount64()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return (u64)(ts.tv_nsec / 1000000) + ((u64)ts.tv_sec * 1000ull);
}
#endif

static inline u64 bswap64_u(u64 v)
{
#ifdef _MSC_VER
	return _byteswap_uint64(v);
#else
	return __builtin_bswap64(v);
#endif
}

static inline int CompareKey9(const u8* a, const u8* b)
{
	u64 a0, b0;
	memcpy(&a0, a, 8);
	memcpy(&b0, b, 8);
	if (a0 != b0)
		return (bswap64_u(a0) < bswap64_u(b0)) ? -1 : 1;
	return (int)a[8] - (int)b[8];
}

static inline bool EqualKey9(const u8* a, const u8* b)
{
	u64 a0, b0;
	memcpy(&a0, a, 8);
	memcpy(&b0, b, 8);
	return (a0 == b0) && (a[8] == b[8]);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define DB_REC_LEN			32
#define DB_FIND_LEN			9
#define DB_MIN_GROW_CNT		2

//we need advanced memory management to reduce memory fragmentation
//everything will be stable up to about 8TB RAM

#define MEM_PAGE_SIZE		(128 * 1024)
#define RECS_IN_PAGE		(MEM_PAGE_SIZE / DB_REC_LEN)
#define MAX_PAGES_CNT		(0xFFFFFFFF / RECS_IN_PAGE)

static_assert(DB_REC_LEN == 32 && RECS_IN_PAGE == 4096, "MemPool::GetRecPtr bit shifts assume DB_REC_LEN=32 and RECS_IN_PAGE=4096");

MemPool::MemPool()
{
	pnt = 0;
}

MemPool::~MemPool()
{
	Clear();
}

void MemPool::Clear()
{
	int cnt = (int)pages.size();
	for (int i = 0; i < cnt; i++)
		free(pages[i]);
	pages.clear();
	pnt = 0;
}

void* MemPool::AllocRec(u32* cmp_ptr)
{
	void* mem;
	if (pages.empty() || (pnt + DB_REC_LEN > MEM_PAGE_SIZE))
	{
		if (pages.size() >= MAX_PAGES_CNT)
			return NULL; //overflow
		void* page = malloc(MEM_PAGE_SIZE);
		if (!page)
			return NULL;
		pages.push_back(page);
		pnt = 0;
	}
	u32 page_ind = (u32)pages.size() - 1;
	mem = (u8*)pages[page_ind] + pnt;
	*cmp_ptr = (page_ind << 12) | (pnt >> 5);
	pnt += DB_REC_LEN;
	return mem;
}

TFastBase::TFastBase()
{
	memset(lists, 0, sizeof(lists));
	memset(Header, 0, sizeof(Header));
	totalBlocks = 0;
}

TFastBase::~TFastBase()
{
	Clear();
}

void TFastBase::Clear()
{
	for (int i = 0; i < 256; i++)
	{
		for (int j = 0; j < 256; j++)
			for (int k = 0; k < 256; k++)
			{
				if (lists[i][j][k].capacity)
					free(lists[i][j][k].data);
				lists[i][j][k].data = NULL;
				lists[i][j][k].capacity = 0;
				lists[i][j][k].cnt = 0;
			}
		mps[i].Clear();
	}
	totalBlocks = 0;
}

u64 TFastBase::GetBlockCnt()
{
	return totalBlocks;
}

// http://en.cppreference.com/w/cpp/algorithm/lower_bound
int TFastBase::lower_bound(const TListRec* list, int mps_ind, const u8* data)
{
	int count = list->cnt;
	if (count == 0)
		return 0;
	const u32* arr = list->capacity ? list->data : list->inline_data;
	int first = 0;
	while (count > 0)
	{
		int step = count >> 1;
		int it = first + step;
		const u8* ptr = (const u8*)mps[mps_ind].GetRecPtr(arr[it]);
		if (CompareKey9(ptr, data) < 0)
		{
			first = it + 1;
			count -= step + 1;
		}
		else
			count = step;
	}
	return first;
}

u8* TFastBase::AddDataBlock(u8* data, int pos)
{
	TListRec* list = &lists[data[0]][data[1]][data[2]];
	u32* arr;
	if (list->capacity == 0)
	{
		if (list->cnt < TLIST_INLINE_CAP)
		{
			arr = list->inline_data;
		}
		else
		{
			u32 newcap = (u32)(TLIST_INLINE_CAP * 2);
			u32* newdata = (u32*)malloc(newcap * sizeof(u32));
			if (!newdata)
				return NULL;
			memcpy(newdata, list->inline_data, list->cnt * sizeof(u32));
			list->data = newdata;
			list->capacity = (u16)newcap;
			arr = newdata;
		}
	}
	else
	{
		if (list->cnt >= list->capacity)
		{
			u32 grow = list->capacity >> 1;
			if (grow < DB_MIN_GROW_CNT)
				grow = DB_MIN_GROW_CNT;
			u32 newcap = list->capacity + grow;
			if (newcap > 0xFFFF)
				newcap = 0xFFFF;
			if (newcap <= list->capacity)
				return NULL; //failed
			u32* newdata = (u32*)realloc(list->data, newcap * sizeof(u32));
			if (!newdata)
				return NULL;
			list->data = newdata;
			list->capacity = (u16)newcap;
		}
		arr = list->data;
	}
	int first = (pos < 0) ? lower_bound(list, data[0], data + 3) : pos;
	if (first < list->cnt)
		memmove(arr + first + 1, arr + first, (list->cnt - first) * sizeof(u32));
	u32 cmp_ptr;
	void* ptr = mps[data[0]].AllocRec(&cmp_ptr);
	if (!ptr)
		return NULL;
	arr[first] = cmp_ptr;
	memcpy(ptr, data + 3, DB_REC_LEN);
	list->cnt++;
	totalBlocks++;
	return (u8*)ptr;
}

u8* TFastBase::FindDataBlock(u8* data)
{
	TListRec* list = &lists[data[0]][data[1]][data[2]];
	if (list->cnt == 0)
		return NULL;
	int first = lower_bound(list, data[0], data + 3);
	if (first == list->cnt)
		return NULL;
	const u32* arr = list->capacity ? list->data : list->inline_data;
	u8* ptr = (u8*)mps[data[0]].GetRecPtr(arr[first]);
	if (!EqualKey9(ptr, data + 3))
		return NULL;
	return ptr;
}

u8* TFastBase::FindOrAddDataBlock(u8* data)
{
	TListRec* list = &lists[data[0]][data[1]][data[2]];
	if (list->cnt == 0)
	{
		AddDataBlock(data, 0);
		return NULL;
	}
	int first = lower_bound(list, data[0], data + 3);
	if (first < list->cnt)
	{
		const u32* arr = list->capacity ? list->data : list->inline_data;
		u8* ptr = (u8*)mps[data[0]].GetRecPtr(arr[first]);
		if (EqualKey9(ptr, data + 3))
			return ptr;
	}
	AddDataBlock(data, first);
	return NULL;
}

namespace {
struct BufferedFileReader
{
	FILE* fp;
	std::vector<u8> buf;
	size_t pos;
	size_t len;

	BufferedFileReader(FILE* f, size_t cap = 1024 * 1024) : fp(f), buf(cap), pos(0), len(0) {}

	inline bool Read(void* dst, size_t n)
	{
		if (pos + n <= len)
		{
			memcpy(dst, buf.data() + pos, n);
			pos += n;
			return true;
		}
		return ReadSlow(dst, n);
	}

	bool ReadSlow(void* dst, size_t n)
	{
		u8* out = (u8*)dst;
		while (n > 0)
		{
			size_t avail = len - pos;
			if (avail == 0)
			{
				len = fread(buf.data(), 1, buf.size(), fp);
				pos = 0;
				if (len == 0)
					return false;
				avail = len;
			}
			size_t chunk = (n < avail) ? n : avail;
			memcpy(out, buf.data() + pos, chunk);
			pos += chunk;
			out += chunk;
			n -= chunk;
		}
		return true;
	}
};

struct BufferedFileWriter
{
	FILE* fp;
	std::vector<u8> buf;
	size_t pos;

	BufferedFileWriter(FILE* f, size_t cap = 1024 * 1024) : fp(f), buf(cap), pos(0) {}

	bool Flush()
	{
		if (pos == 0)
			return true;
		if (fwrite(buf.data(), 1, pos, fp) != pos)
			return false;
		pos = 0;
		return true;
	}

	inline bool Write(const void* src, size_t n)
	{
		if (pos + n <= buf.size())
		{
			memcpy(buf.data() + pos, src, n);
			pos += n;
			return true;
		}
		return WriteSlow(src, n);
	}

	bool WriteSlow(const void* src, size_t n)
	{
		const u8* in = (const u8*)src;
		while (n > 0)
		{
			size_t space = buf.size() - pos;
			if (space == 0)
			{
				if (!Flush())
					return false;
				space = buf.size();
			}
			size_t chunk = (n < space) ? n : space;
			memcpy(buf.data() + pos, in, chunk);
			pos += chunk;
			in += chunk;
			n -= chunk;
		}
		return true;
	}
};
} // namespace

bool TFastBase::LoadFromFile(char* fn)
{
	Clear();
	FILE* fp = fopen(fn, "rb");
	if (!fp)
		return false;
	BufferedFileReader reader(fp);
	if (!reader.Read(Header, sizeof(Header)))
	{
		fclose(fp);
		return false;
	}
	for (int i = 0; i < 256; i++)
		for (int j = 0; j < 256; j++)
			for (int k = 0; k < 256; k++)
			{
				TListRec* list = &lists[i][j][k];
				u16 cnt = 0;
				if (!reader.Read(&cnt, 2))
				{
					fclose(fp);
					return false;
				}
				list->cnt = cnt;
				if (cnt)
				{
					u32* arr;
					if (cnt <= TLIST_INLINE_CAP)
					{
						list->capacity = 0;
						arr = list->inline_data;
					}
					else
					{
						u32 grow = cnt >> 1;
						if (grow < DB_MIN_GROW_CNT)
							grow = DB_MIN_GROW_CNT;
						u32 newcap = cnt + grow;
						if (newcap > 0xFFFF)
							newcap = 0xFFFF;
						u32* newdata = (u32*)malloc(newcap * sizeof(u32));
						if (!newdata)
						{
							fclose(fp);
							return false;
						}
						list->data = newdata;
						list->capacity = (u16)newcap;
						arr = newdata;
					}

					for (int m = 0; m < cnt; m++)
					{
						u32 cmp_ptr;
						void* ptr = mps[i].AllocRec(&cmp_ptr);
						if (!ptr || !reader.Read(ptr, DB_REC_LEN))
						{
							fclose(fp);
							return false;
						}
						arr[m] = cmp_ptr;
					}
					totalBlocks += cnt;
				}
			}
	fclose(fp);
	return true;
}

bool TFastBase::SaveToFile(char* fn)
{
	FILE* fp = fopen(fn, "wb");
	if (!fp)
		return false;
	BufferedFileWriter writer(fp);
	if (!writer.Write(Header, sizeof(Header)))
	{
		fclose(fp);
		return false;
	}
	for (int i = 0; i < 256; i++)
		for (int j = 0; j < 256; j++)
			for (int k = 0; k < 256; k++)
			{
				const TListRec* list = &lists[i][j][k];
				if (!writer.Write(&list->cnt, 2))
				{
					fclose(fp);
					return false;
				}
				if (list->cnt)
				{
					const u32* arr = list->capacity ? list->data : list->inline_data;
					for (int m = 0; m < list->cnt; m++)
					{
						void* ptr = mps[i].GetRecPtr(arr[m]);
						if (!writer.Write(ptr, DB_REC_LEN))
						{
							fclose(fp);
							return false;
						}
					}
				}
			}
	if (!writer.Flush())
	{
		fclose(fp);
		return false;
	}
	fclose(fp);
	return true;
}

bool TFastBase::SaveTamesToFile(char* fn, u64 max_blocks, u64* out_saved, u64* out_merged, u32* out_max_weight)
{
	u64 hist[256];
	memset(hist, 0, sizeof(hist));
	u64 merged_hits = 0;
	u32 max_w = 0;

	// Pass 1: O(M) histogram of Heavy-Tree weights stored in record byte [DB_REC_LEN - 1]
	for (int i = 0; i < 256; i++)
		for (int j = 0; j < 256; j++)
			for (int k = 0; k < 256; k++)
			{
				const TListRec* list = &lists[i][j][k];
				if (!list->cnt)
					continue;
				const u32* arr = list->capacity ? list->data : list->inline_data;
				for (int m = 0; m < list->cnt; m++)
				{
					const u8* ptr = (const u8*)mps[i].GetRecPtr(arr[m]);
					u8 w = ptr[DB_REC_LEN - 1];
					hist[w]++;
					if (w > 1)
						merged_hits += (u64)(w - 1);
					if (w > max_w)
						max_w = w;
				}
			}

	bool prune = (max_blocks > 0) && (totalBlocks > max_blocks);
	int cut_w = 0;
	u64 tie_budget = 0;
	if (prune)
	{
		u64 acc = 0;
		for (int w = 255; w >= 0; w--)
		{
			if (acc + hist[w] >= max_blocks)
			{
				cut_w = w;
				tie_budget = max_blocks - acc;
				break;
			}
			acc += hist[w];
		}
	}

	FILE* fp = fopen(fn, "wb");
	if (!fp)
		return false;
	BufferedFileWriter writer(fp);
	if (!writer.Write(Header, sizeof(Header)))
	{
		fclose(fp);
		return false;
	}

	u64 saved_cnt = 0;
	std::vector<const u8*> keep_ptrs;
	u8 rec_buf[DB_REC_LEN];

	for (int i = 0; i < 256; i++)
		for (int j = 0; j < 256; j++)
			for (int k = 0; k < 256; k++)
			{
				const TListRec* list = &lists[i][j][k];
				if (!list->cnt)
				{
					u16 zero = 0;
					if (!writer.Write(&zero, 2))
					{
						fclose(fp);
						return false;
					}
					continue;
				}
				const u32* arr = list->capacity ? list->data : list->inline_data;
				keep_ptrs.clear();
				for (int m = 0; m < list->cnt; m++)
				{
					const u8* ptr = (const u8*)mps[i].GetRecPtr(arr[m]);
					if (prune)
					{
						int w = (int)ptr[DB_REC_LEN - 1];
						if (w < cut_w)
							continue;
						if (w == cut_w)
						{
							if (tie_budget == 0)
								continue;
							tie_budget--;
						}
					}
					keep_ptrs.push_back(ptr);
				}
				u16 out_cnt = (u16)keep_ptrs.size();
				if (!writer.Write(&out_cnt, 2))
				{
					fclose(fp);
					return false;
				}
				for (size_t m = 0; m < keep_ptrs.size(); m++)
				{
					memcpy(rec_buf, keep_ptrs[m], DB_REC_LEN);
					rec_buf[DB_REC_LEN - 1] = TAME; // normalize saved type to TAME (0)
					if (!writer.Write(rec_buf, DB_REC_LEN))
					{
						fclose(fp);
						return false;
					}
				}
				saved_cnt += out_cnt;
			}

	if (!writer.Flush())
	{
		fclose(fp);
		return false;
	}
	fclose(fp);
	if (out_saved) *out_saved = saved_cnt;
	if (out_merged) *out_merged = merged_hits;
	if (out_max_weight) *out_max_weight = max_w;
	return true;
}

bool IsFileExist(char* fn)
{
	FILE* fp = fopen(fn, "rb");
	if (!fp)
		return false;
	fclose(fp);
	return true;
}

int GetExeDir(char* out_dir, int out_dir_size)
{
	if (!out_dir || out_dir_size == 0) return 0;
	out_dir[0] = '\0';

#ifdef _WIN32
	DWORD len = GetModuleFileNameA(NULL, out_dir, (DWORD)out_dir_size);
	if (len == 0) return 0;

	// If the buffer is too small, Windows returns out_dir_size (truncated) for GetModuleFileNameA.
	if ((int)len >= out_dir_size) {
		out_dir[0] = '\0';
		return 0;
	}

	// Cut off exe name, leave directory
	char* last_slash = strrchr(out_dir, '\\');
	if (last_slash) *last_slash = '\0';
	return 1;

#else
	// /proc/self/exe is a symlink to the running executable on Linux
	ssize_t len = readlink("/proc/self/exe", out_dir, out_dir_size - 1);
	if (len < 0) return 0;

	// readlink does NOT null-terminate
	out_dir[len] = '\0';

	// Cut off exe name, leave directory
	char* last_slash = strrchr(out_dir, '/');
	if (last_slash) *last_slash = '\0';
	return 1;
#endif
}
