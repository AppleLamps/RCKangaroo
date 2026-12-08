// This file is a part of RCKangTurbo software
// (c) 2026, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


//PTX asm
//"volatile" is important
#define add_64(res, a, b)				asm volatile ("add.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b)  );
#define add_cc_64(res, a, b)			asm volatile ("add.cc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b)  );
#define addc_64(res, a, b)				asm volatile ("addc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b));
#define addc_cc_64(res, a, b)			asm volatile ("addc.cc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b)  );

#define add_32(res, a, b)				asm volatile ("add.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b)  );
#define add_cc_32(res, a, b)			asm volatile ("add.cc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b)  );
#define addc_32(res, a, b)				asm volatile ("addc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
#define addc_cc_32(res, a, b)			asm volatile ("addc.cc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b)  );

#define sub_64(res, a, b)				asm volatile ("sub.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b));
#define sub_cc_64(res, a, b)			asm volatile ("sub.cc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b) );
#define subc_cc_64(res, a, b)			asm volatile ("subc.cc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b)  );
#define subc_64(res, a, b)				asm volatile ("subc.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b));

#define sub_32(res, a, b)				asm volatile ("sub.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b) );
#define sub_cc_32(res, a, b)			asm volatile ("sub.cc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b) );
#define subc_cc_32(res, a, b)			asm volatile ("subc.cc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b)  );
#define subc_32(res, a, b)				asm volatile ("subc.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));

#define mul_lo_64(res, a, b)			asm volatile ("mul.lo.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b));
#define mul_hi_64(res, a, b)			asm volatile ("mul.hi.u64 %0, %1, %2;" : "=l"(res) : "l"(a), "l"(b));
#define mad_lo_64(res, a, b, c)			asm volatile ("mad.lo.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );
#define mad_hi_64(res, a, b, c)			asm volatile ("mad.hi.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );
#define mad_lo_cc_64(res, a, b, c)		asm volatile ("mad.lo.cc.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );
#define mad_hi_cc_64(res, a, b, c)		asm volatile ("mad.hi.cc.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );
#define madc_lo_64(res, a, b, c)		asm volatile ("madc.lo.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c));
#define madc_hi_64(res, a, b, c)		asm volatile ("madc.hi.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c));
#define madc_lo_cc_64(res, a, b, c)		asm volatile ("madc.lo.cc.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );
#define madc_hi_cc_64(res, a, b, c)		asm volatile ("madc.hi.cc.u64 %0, %1, %2, %3;" : "=l"(res) : "l"(a), "l"(b), "l"(c) );

#define mul_lo_32(res, a, b)			asm volatile ("mul.lo.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
#define mul_hi_32(res, a, b)			asm volatile ("mul.hi.u32 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
#define mad_lo_32(res, a, b, c)			asm volatile ("mad.lo.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define mad_hi_32(res, a, b, c)			asm volatile ("mad.hi.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define mad_lo_cc_32(res, a, b, c)		asm volatile ("mad.lo.cc.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define mad_hi_cc_32(res, a, b, c)		asm volatile ("mad.hi.cc.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define madc_lo_32(res, a, b, c)		asm volatile ("madc.lo.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define madc_hi_32(res, a, b, c)		asm volatile ("madc.hi.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define madc_lo_cc_32(res, a, b, c)		asm volatile ("madc.lo.cc.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
#define madc_hi_cc_32(res, a, b, c)		asm volatile ("madc.hi.cc.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));

#define mul_wide_32(res, a, b)			asm volatile ("mul.wide.u32 %0, %1, %2;" : "=l"(res) : "r"(a), "r"(b));
#define mad_wide_32(res,a,b,c)			asm volatile ("mad.wide.u32 %0, %1, %2, %3;" : "=l"(res) : "r"(a), "r"(b), "l"(c) );

#define st_cs_v4_b32(addr,val)			asm volatile("st.cs.global.v4.b32 [%0], {%1, %2, %3, %4};\n":: "l"(addr), "r"((val).x), "r"((val).y), "r"((val).z), "r"((val).w));
#define st_cs_b32(addr, val)			asm volatile("st.global.cs.b32 [%0], %1;" :: "l"((unsigned long long)(addr)), "r"(val) : "memory");
#define st_cs_b16(addr, val)			asm volatile("st.global.cs.b16 [%0], %1;" :: "l"((unsigned long long)(addr)), "r"(val) : "memory");


//P-related constants
#define P_0			0xFFFFFFFEFFFFFC2Full
#define P_123		0xFFFFFFFFFFFFFFFFull
#define P_INV32		0x000003D1

#define Add192to192(res, val) { \
  add_cc_64((res)[0], (res)[0], (val)[0]); \
  addc_cc_64((res)[1], (res)[1], (val)[1]); \
  addc_64((res)[2], (res)[2], (val)[2]); }

#define Sub192from192(res, val) { \
  sub_cc_64((res)[0], (res)[0], (val)[0]); \
  subc_cc_64((res)[1], (res)[1], (val)[1]); \
  subc_64((res)[2], (res)[2], (val)[2]); }

#define Copy_int4_x2(dst, src) {\
  ((int4*)(dst))[0] = ((int4*)(src))[0]; \
  ((int4*)(dst))[1] = ((int4*)(src))[1]; }

#define Copy_u64_x4(dst, src) {\
  ((u64*)(dst))[0] = ((u64*)(src))[0]; \
  ((u64*)(dst))[1] = ((u64*)(src))[1]; \
  ((u64*)(dst))[2] = ((u64*)(src))[2]; \
  ((u64*)(dst))[3] = ((u64*)(src))[3]; }

__device__ __forceinline__ void NegModP(u64* res)
{
	sub_cc_64(res[0], P_0, res[0]);
	subc_cc_64(res[1], P_123, res[1]);
	subc_cc_64(res[2], P_123, res[2]);
	subc_64(res[3], P_123, res[3]);
}

__device__ __forceinline__ void SubModP(u64* res, u64* val1, u64* val2)
{
	sub_cc_64(res[0], val1[0], val2[0]);
    subc_cc_64(res[1], val1[1], val2[1]);
    subc_cc_64(res[2], val1[2], val2[2]);
    subc_cc_64(res[3], val1[3], val2[3]);
    u32 carry;
    subc_32(carry, 0, 0);
    if (carry)
    { 
		add_cc_64(res[0], res[0], P_0);
		addc_cc_64(res[1], res[1], P_123);
		addc_cc_64(res[2], res[2], P_123);
		addc_64(res[3], res[3], P_123);
    }
}

__device__ __forceinline__ void AddModP(u64* res, u64* val1, u64* val2)
{
	u64 tmp[4];
	u32 carry;
	add_cc_64(tmp[0], val1[0], val2[0]);
	addc_cc_64(tmp[1], val1[1], val2[1]);
	addc_cc_64(tmp[2], val1[2], val2[2]);
	addc_cc_64(tmp[3], val1[3], val2[3]);	
	addc_32(carry, 0, 0);
	Copy_u64_x4(res, tmp);

	sub_cc_64(res[0], res[0], P_0);
	subc_cc_64(res[1], res[1], P_123);
	subc_cc_64(res[2], res[2], P_123);
	subc_cc_64(res[3], res[3], P_123);
	subc_cc_32(carry, carry, 0);
	subc_32(carry, 0, 0);
	if (carry)
		Copy_u64_x4(res, tmp);
}

__device__ __forceinline__ void add_320_to_256(u64* res, u64* val)
{
	add_cc_64(res[0], res[0], val[0]);
	addc_cc_64(res[1], res[1], val[1]);
	addc_cc_64(res[2], res[2], val[2]);
	addc_cc_64(res[3], res[3], val[3]);
	addc_64(res[4], val[4], 0ull);
}

//mul 256bit by 0x1000003D1
__device__ __forceinline__ void mul_256_by_P0inv(u32* res, u32* val)
{
	u64 tmp64[7];
	u32* tmp = (u32*)tmp64;
	mul_wide_32(*(u64*)res, val[0], P_INV32);
	mul_wide_32(tmp64[0], val[1], P_INV32);
	mul_wide_32(tmp64[1], val[2], P_INV32);
	mul_wide_32(tmp64[2], val[3], P_INV32);
	mul_wide_32(tmp64[3], val[4], P_INV32);
	mul_wide_32(tmp64[4], val[5], P_INV32);
	mul_wide_32(tmp64[5], val[6], P_INV32);
	mul_wide_32(tmp64[6], val[7], P_INV32);

	add_cc_32(res[1], res[1], tmp[0]);
	addc_cc_32(res[2], tmp[1], tmp[2]);
	addc_cc_32(res[3], tmp[3], tmp[4]);
	addc_cc_32(res[4], tmp[5], tmp[6]);
	addc_cc_32(res[5], tmp[7], tmp[8]);
	addc_cc_32(res[6], tmp[9], tmp[10]);
	addc_cc_32(res[7], tmp[11], tmp[12]);
	addc_32(res[8], tmp[13], 0); //t[13] cannot be MAX_UINT so we wont have carry here for r[9]

	add_cc_32(res[1], res[1], val[0]);
	addc_cc_32(res[2], res[2], val[1]);
	addc_cc_32(res[3], res[3], val[2]);
	addc_cc_32(res[4], res[4], val[3]);
	addc_cc_32(res[5], res[5], val[4]);
	addc_cc_32(res[6], res[6], val[5]);
	addc_cc_32(res[7], res[7], val[6]);
	addc_cc_32(res[8], res[8], val[7]);
	addc_32(res[9], 0, 0);
}

//mul 256bit by 64bit
__device__ __forceinline__ void mul_256_by_64(u64* res, u64* val256, u64 val64)
{
	u64 tmp64[7];
	u32* tmp = (u32*)tmp64;
	u32* rs = (u32*)res;
	u32* a = (u32*)val256;
	u32* b = (u32*)&val64;

	mul_wide_32(res[0], a[0], b[0]);
	mul_wide_32(tmp64[0], a[1], b[0]);
	mul_wide_32(tmp64[1], a[2], b[0]);
	mul_wide_32(tmp64[2], a[3], b[0]);
	mul_wide_32(tmp64[3], a[4], b[0]);
	mul_wide_32(tmp64[4], a[5], b[0]);
	mul_wide_32(tmp64[5], a[6], b[0]);
	mul_wide_32(tmp64[6], a[7], b[0]);

	add_cc_32(rs[1], rs[1], tmp[0]);
	addc_cc_32(rs[2], tmp[1], tmp[2]);
	addc_cc_32(rs[3], tmp[3], tmp[4]);
	addc_cc_32(rs[4], tmp[5], tmp[6]);
	addc_cc_32(rs[5], tmp[7], tmp[8]);
	addc_cc_32(rs[6], tmp[9], tmp[10]);
	addc_cc_32(rs[7], tmp[11], tmp[12]);
	addc_32(rs[8], tmp[13], 0); //we cannot get carry here for rs[9] because mul 8+1=9 words, rs[9] is 10th word

	u64 kk[7];
	u32* k = (u32*)kk;
	mul_wide_32(kk[0], a[0], b[1]);
	mul_wide_32(tmp64[0], a[1], b[1]);
	mul_wide_32(tmp64[1], a[2], b[1]);
	mul_wide_32(tmp64[2], a[3], b[1]);
	mul_wide_32(tmp64[3], a[4], b[1]);
	mul_wide_32(tmp64[4], a[5], b[1]);
	mul_wide_32(tmp64[5], a[6], b[1]);
	mul_wide_32(tmp64[6], a[7], b[1]);

	add_cc_32(k[1], k[1], tmp[0]);
	addc_cc_32(k[2], tmp[1], tmp[2]);
	addc_cc_32(k[3], tmp[3], tmp[4]);
	addc_cc_32(k[4], tmp[5], tmp[6]);
	addc_cc_32(k[5], tmp[7], tmp[8]);
	addc_cc_32(k[6], tmp[9], tmp[10]);
	addc_cc_32(k[7], tmp[11], tmp[12]);
	addc_32(k[8], tmp[13], 0); //we cannot get carry here for k[9] because mul 8+1=9 words, k[9] is 10th word

	add_cc_32(rs[1], rs[1], k[0]);
	addc_cc_32(rs[2], rs[2], k[1]);
	addc_cc_32(rs[3], rs[3], k[2]);
	addc_cc_32(rs[4], rs[4], k[3]);
	addc_cc_32(rs[5], rs[5], k[4]);
	addc_cc_32(rs[6], rs[6], k[5]);
	addc_cc_32(rs[7], rs[7], k[6]);
	addc_cc_32(rs[8], rs[8], k[7]);
	addc_32(rs[9], k[8], 0);
}

__device__ __forceinline__ void MulModP(u64 *res, u64 *val1, u64 *val2)
{
	u64 buff[8], tmp[5], tmp2[2], tmp3;
//calc 512 bits
	mul_256_by_64(tmp, val1, val2[1]);
	mul_256_by_64(buff, val1, val2[0]);
	add_320_to_256(buff + 1, tmp);
	mul_256_by_64(tmp, val1, val2[2]);
	add_320_to_256(buff + 2, tmp);
	mul_256_by_64(tmp, val1, val2[3]);
	add_320_to_256(buff + 3, tmp);
//fast mod P
	mul_256_by_P0inv((u32*)tmp, (u32*)(buff + 4));
	add_cc_64(buff[0], buff[0], tmp[0]);
	addc_cc_64(buff[1], buff[1], tmp[1]);
	addc_cc_64(buff[2], buff[2], tmp[2]);
	addc_cc_64(buff[3], buff[3], tmp[3]);
	addc_64(tmp[4], tmp[4], 0ull);
//see mul_256_by_P0inv for details
	u32* t32 = (u32*)tmp;
	u32* a32 = (u32*)tmp2;
	u32* k = (u32*)&tmp3;
	mul_wide_32(tmp2[0], t32[8], P_INV32);
	mul_wide_32(tmp3, t32[9], P_INV32);
	add_cc_32(a32[1], a32[1], k[0]);
	addc_32(a32[2], k[1], 0); //we cannot get carry here for a32[3]
	add_cc_32(a32[1], a32[1], t32[8]);
	addc_cc_32(a32[2], a32[2], t32[9]);
	addc_32(a32[3], 0, 0);

	add_cc_64(res[0], buff[0], tmp2[0]);
	addc_cc_64(res[1], buff[1], tmp2[1]);
	addc_cc_64(res[2], buff[2], 0ull);
	addc_64(res[3], buff[3], 0ull);
}

__device__ __forceinline__ void add_320_to_256s(u32* res, u64 _v1, u64 _v2, u64 _v3, u64 _v4, u64 _v5, u64 _v6, u64 _v7, u64 _v8)
{
	u32* v1 = (u32*)&_v1;
	u32* v2 = (u32*)&_v2;
	u32* v3 = (u32*)&_v3;
	u32* v4 = (u32*)&_v4;
	u32* v5 = (u32*)&_v5;
	u32* v6 = (u32*)&_v6;
	u32* v7 = (u32*)&_v7;
	u32* v8 = (u32*)&_v8;

	add_cc_32(res[0], res[0], v1[0]);
	addc_cc_32(res[1], res[1], v1[1]);
	addc_cc_32(res[2], res[2], v3[0]);
	addc_cc_32(res[3], res[3], v3[1]);
	addc_cc_32(res[4], res[4], v5[0]);
	addc_cc_32(res[5], res[5], v5[1]);
	addc_cc_32(res[6], res[6], v7[0]);
	addc_cc_32(res[7], res[7], v7[1]);
	addc_32(res[8], res[8], 0);

	add_cc_32(res[1], res[1], v2[0]);
	addc_cc_32(res[2], res[2], v2[1]);
	addc_cc_32(res[3], res[3], v4[0]);
	addc_cc_32(res[4], res[4], v4[1]);
	addc_cc_32(res[5], res[5], v6[0]);
	addc_cc_32(res[6], res[6], v6[1]);
	addc_cc_32(res[7], res[7], v8[0]);
	addc_cc_32(res[8], res[8], v8[1]);
	addc_32(res[9], 0, 0);
}

__device__ __forceinline__ void SqrModP(u64* res, u64* val)
{
	u64 buff[8], tmp[5], tmp2[2], tmp3, mm;
	u32* a = (u32*)val;
	u64 mar[28];
	u32* b32 = (u32*)buff;
	u32* m32 = (u32*)mar;
//calc 512 bits
	mul_wide_32(mar[0], a[1], a[0]); //ab
	mul_wide_32(mar[1], a[2], a[0]); //ac
	mul_wide_32(mar[2], a[3], a[0]); //ad
	mul_wide_32(mar[3], a[4], a[0]); //ae
	mul_wide_32(mar[4], a[5], a[0]); //af
	mul_wide_32(mar[5], a[6], a[0]); //ag
	mul_wide_32(mar[6], a[7], a[0]); //ah
	mul_wide_32(mar[7], a[2], a[1]); //bc
	mul_wide_32(mar[8], a[3], a[1]); //bd
	mul_wide_32(mar[9], a[4], a[1]); //be
	mul_wide_32(mar[10], a[5], a[1]); //bf
	mul_wide_32(mar[11], a[6], a[1]); //bg
	mul_wide_32(mar[12], a[7], a[1]); //bh
	mul_wide_32(mar[13], a[3], a[2]); //cd
	mul_wide_32(mar[14], a[4], a[2]); //ce
	mul_wide_32(mar[15], a[5], a[2]); //cf
	mul_wide_32(mar[16], a[6], a[2]); //cg
	mul_wide_32(mar[17], a[7], a[2]); //ch
	mul_wide_32(mar[18], a[4], a[3]); //de
	mul_wide_32(mar[19], a[5], a[3]); //df
	mul_wide_32(mar[20], a[6], a[3]); //dg
	mul_wide_32(mar[21], a[7], a[3]); //dh
	mul_wide_32(mar[22], a[5], a[4]); //ef
	mul_wide_32(mar[23], a[6], a[4]); //eg
	mul_wide_32(mar[24], a[7], a[4]); //eh
	mul_wide_32(mar[25], a[6], a[5]); //fg
	mul_wide_32(mar[26], a[7], a[5]); //fh
	mul_wide_32(mar[27], a[7], a[6]); //gh
//a
	mul_wide_32(buff[0], a[0], a[0]); //aa
	add_cc_32(b32[1], b32[1], m32[0]);
	addc_cc_32(b32[2], m32[1], m32[2]);
	addc_cc_32(b32[3], m32[3], m32[4]);
	addc_cc_32(b32[4], m32[5], m32[6]);
	addc_cc_32(b32[5], m32[7], m32[8]);
	addc_cc_32(b32[6], m32[9], m32[10]);
	addc_cc_32(b32[7], m32[11], m32[12]);
	addc_cc_32(b32[8], m32[13], 0);
	b32[9] = 0;
//b+	 
	mul_wide_32(mm, a[1], a[1]); //bb
	add_320_to_256s(b32 + 1, mar[0], mm, mar[7], mar[8], mar[9], mar[10], mar[11], mar[12]);
	mul_wide_32(mm, a[2], a[2]); //cc
	add_320_to_256s(b32 + 2, mar[1], mar[7], mm, mar[13], mar[14], mar[15], mar[16], mar[17]);
	mul_wide_32(mm, a[3], a[3]); //dd
	add_320_to_256s(b32 + 3, mar[2], mar[8], mar[13], mm, mar[18], mar[19], mar[20], mar[21]);
	mul_wide_32(mm, a[4], a[4]); //ee
	add_320_to_256s(b32 + 4, mar[3], mar[9], mar[14], mar[18], mm, mar[22], mar[23], mar[24]);
	mul_wide_32(mm, a[5], a[5]); //ff
	add_320_to_256s(b32 + 5, mar[4], mar[10], mar[15], mar[19], mar[22], mm, mar[25], mar[26]);
	mul_wide_32(mm, a[6], a[6]); //gg
	add_320_to_256s(b32 + 6, mar[5], mar[11], mar[16], mar[20], mar[23], mar[25], mm, mar[27]);
	mul_wide_32(mm, a[7], a[7]); //hh
	add_320_to_256s(b32 + 7, mar[6], mar[12], mar[17], mar[21], mar[24], mar[26], mar[27], mm);
//fast mod P
	mul_256_by_P0inv((u32*)tmp, (u32*)(buff + 4));
	add_cc_64(buff[0], buff[0], tmp[0]);
	addc_cc_64(buff[1], buff[1], tmp[1]);
	addc_cc_64(buff[2], buff[2], tmp[2]);
	addc_cc_64(buff[3], buff[3], tmp[3]);
	addc_64(tmp[4], tmp[4], 0ull);
//see mul_256_by_P0inv for details
	u32* t32 = (u32*)tmp;
	u32* a32 = (u32*)tmp2;
	u32* k = (u32*)&tmp3;
	mul_wide_32(tmp2[0], t32[8], P_INV32);
	mul_wide_32(tmp3, t32[9], P_INV32);
	add_cc_32(a32[1], a32[1], k[0]);
	addc_32(a32[2], k[1], 0); //we cannot get carry here for a32[3]
	add_cc_32(a32[1], a32[1], t32[8]);
	addc_cc_32(a32[2], a32[2], t32[9]);
	addc_32(a32[3], 0, 0);

	add_cc_64(res[0], buff[0], tmp2[0]);
	addc_cc_64(res[1], buff[1], tmp2[1]);
	addc_cc_64(res[2], buff[2], 0ull);
	addc_64(res[3], buff[3], 0ull);
}

__device__ __forceinline__ void add_288(u32* res, u32* val1, u32* val2)
{
	add_cc_32(res[0], val1[0], val2[0]);
	addc_cc_32(res[1], val1[1], val2[1]);
	addc_cc_32(res[2], val1[2], val2[2]);
	addc_cc_32(res[3], val1[3], val2[3]);
	addc_cc_32(res[4], val1[4], val2[4]);
	addc_cc_32(res[5], val1[5], val2[5]);
	addc_cc_32(res[6], val1[6], val2[6]);
	addc_cc_32(res[7], val1[7], val2[7]);
	addc_32(res[8], val1[8], val2[8]);
}

__device__ __forceinline__ void neg_288(u32* res)
{
	sub_cc_32(res[0], 0, res[0]);
	subc_cc_32(res[1], 0, res[1]);
	subc_cc_32(res[2], 0, res[2]);
	subc_cc_32(res[3], 0, res[3]);
	subc_cc_32(res[4], 0, res[4]);
	subc_cc_32(res[5], 0, res[5]);
	subc_cc_32(res[6], 0, res[6]);
	subc_cc_32(res[7], 0, res[7]);
	subc_32(res[8], 0, res[8]);
}

__device__ __forceinline__ void mul_288_by_i32(u32* res, u32* val288, int ival32)
{
	u32 val32 = abs(ival32);
	u64 tmp64[4];
	u32* tmp = (u32*)tmp64;
	u64* r32 = (u64*)res; 
	mul_wide_32(r32[0], val288[0], val32);
	mul_wide_32(r32[1], val288[2], val32);
	mul_wide_32(r32[2], val288[4], val32);
	mul_wide_32(r32[3], val288[6], val32);
	mul_wide_32(tmp64[0], val288[1], val32);
	mul_wide_32(tmp64[1], val288[3], val32);
	mul_wide_32(tmp64[2], val288[5], val32);
	mul_wide_32(tmp64[3], val288[7], val32);

	add_cc_32(res[1], res[1], tmp[0]);
	addc_cc_32(res[2], res[2], tmp[1]);
	addc_cc_32(res[3], res[3], tmp[2]);
	addc_cc_32(res[4], res[4], tmp[3]);
	addc_cc_32(res[5], res[5], tmp[4]);
	addc_cc_32(res[6], res[6], tmp[5]);
	addc_cc_32(res[7], res[7], tmp[6]);
	madc_lo_32(res[8], val288[8], val32, tmp[7]);

	if (ival32 < 0)
		neg_288(res);
}

__device__ __forceinline__ void set_288_i32(u32* res, int val)
{
	res[0] = val;
	res[1] = (val < 0) ? 0xFFFFFFFF : 0;
	res[2] = res[1];
	res[3] = res[1];
	res[4] = res[1];
	res[5] = res[1];
	res[6] = res[1];
	res[7] = res[1];
	res[8] = res[1];
}

//mul P by 32bit, get 288bit result
__device__ __forceinline__ void mul_P_by_32(u32* res, u32 val)
{
	__align__(8) u32 tmp[3];
	mul_wide_32(*(u64*)tmp, val, P_INV32);
	add_cc_32(tmp[1], tmp[1], val);
	addc_32(tmp[2], 0, 0);

	sub_cc_32(res[0], 0, tmp[0]);
	subc_cc_32(res[1], 0, tmp[1]);
	subc_cc_32(res[2], 0, tmp[2]);
	subc_cc_32(res[3], 0, 0);
	subc_cc_32(res[4], 0, 0);
	subc_cc_32(res[5], 0, 0);
	subc_cc_32(res[6], 0, 0);
	subc_cc_32(res[7], 0, 0);
	subc_32(res[8], val, 0);
}

__device__ __forceinline__ void shiftR_288_by_30(u32* res)
{
	res[0] = __funnelshift_r(res[0], res[1], 30);
	res[1] = __funnelshift_r(res[1], res[2], 30);
	res[2] = __funnelshift_r(res[2], res[3], 30);
	res[3] = __funnelshift_r(res[3], res[4], 30);
	res[4] = __funnelshift_r(res[4], res[5], 30);
	res[5] = __funnelshift_r(res[5], res[6], 30);
	res[6] = __funnelshift_r(res[6], res[7], 30);
	res[7] = __funnelshift_r(res[7], res[8], 30);
	res[8] = ((int)res[8]) >> 30;
}

__device__ __forceinline__ void add_288_P(u32* res)
{
	add_cc_32(res[0], res[0], 0xFFFFFC2F);
	addc_cc_32(res[1], res[1], 0xFFFFFFFE);
	addc_cc_32(res[2], res[2], 0xFFFFFFFF);
	addc_cc_32(res[3], res[3], 0xFFFFFFFF);
	addc_cc_32(res[4], res[4], 0xFFFFFFFF);
	addc_cc_32(res[5], res[5], 0xFFFFFFFF);
	addc_cc_32(res[6], res[6], 0xFFFFFFFF);
	addc_cc_32(res[7], res[7], 0xFFFFFFFF);
	addc_32(res[8], res[8], 0);
}

__device__ __forceinline__ void sub_288_P(u32* res)
{
	sub_cc_32(res[0], res[0], 0xFFFFFC2F);
	subc_cc_32(res[1], res[1], 0xFFFFFFFE);
	subc_cc_32(res[2], res[2], 0xFFFFFFFF);
	subc_cc_32(res[3], res[3], 0xFFFFFFFF);
	subc_cc_32(res[4], res[4], 0xFFFFFFFF);
	subc_cc_32(res[5], res[5], 0xFFFFFFFF);
	subc_cc_32(res[6], res[6], 0xFFFFFFFF);
	subc_cc_32(res[7], res[7], 0xFFFFFFFF);
	subc_32(res[8], res[8], 0);
}

#define APPLY_DIV_SHIFT()	matrix[0] <<= index; matrix[1] <<= index; kbnt -= index; _val >>= index;  
#define DO_INV_STEP()		{kbnt = -kbnt; int tmp = -_modp; _modp = _val; _val = tmp; tmp = -matrix[0]; \
							matrix[0] = matrix[2]; matrix[2] = tmp; tmp = -matrix[1]; matrix[1] = matrix[3]; matrix[3] = tmp;}

// https://tches.iacr.org/index.php/TCHES/article/download/8298/7648/4494
//a bit tricky
//res must be at least 288bits
__device__ __forceinline__ void InvModP(u32* res)
{
	int matrix[4], _val, _modp, index, cnt, mx, kbnt;
	__align__(8) u32 modp[9];
	__align__(8) u32 val[9];
	__align__(8) u32 a[9];
	__align__(8) u32 tmp[4][9+1]; //+1 because we need alignment 64bit for tmp[>0]

	((u64*)modp)[0] = P_0;
	((u64*)modp)[1] = P_123;
	((u64*)modp)[2] = P_123;
	((u64*)modp)[3] = P_123;
	modp[8] = 0;
	res[8] = 0;
	val[0] = res[0]; val[1] = res[1]; val[2] = res[2]; val[3] = res[3];
	val[4] = res[4]; val[5] = res[5]; val[6] = res[6]; val[7] = res[7];
	val[8] = 0;
	matrix[0] = matrix[3] = 1;
	matrix[1] = matrix[2] = 0;
	kbnt = -1;
	_val = (int)res[0];
	_modp = (int)P_0;
	index = __ffs(_val | 0x40000000) - 1;
	APPLY_DIV_SHIFT();
	cnt = 30 - index;
	while (cnt > 0)
	{
		if (kbnt < 0)
			DO_INV_STEP();
		mx = (kbnt + 1 < cnt) ? 31 - kbnt : 32 - cnt;
		i32 mul = (-_modp * _val) & 7;
		mul &= 0xFFFFFFFF >> mx;
		_val += _modp * mul;
		matrix[2] += matrix[0] * mul;
		matrix[3] += matrix[1] * mul;
		index = __ffs(_val | (1 << cnt)) - 1;
		APPLY_DIV_SHIFT();
		cnt -= index;
	}
	mul_288_by_i32(tmp[0], modp, matrix[0]);
	mul_288_by_i32(tmp[1], val, matrix[1]);
	mul_288_by_i32(tmp[2], modp, matrix[2]);
	mul_288_by_i32(tmp[3], val, matrix[3]);
	add_288(modp, tmp[0], tmp[1]);
	shiftR_288_by_30(modp);
	add_288(val, tmp[2], tmp[3]);
	shiftR_288_by_30(val);
	set_288_i32(tmp[1], matrix[1]);
	set_288_i32(tmp[3], matrix[3]);
	mul_P_by_32(res, (tmp[1][0] * 0xD2253531) & 0x3FFFFFFF);
	add_288(res, res, tmp[1]);
	shiftR_288_by_30(res);
	mul_P_by_32(a, (tmp[3][0] * 0xD2253531) & 0x3FFFFFFF);
	add_288(a, a, tmp[3]);
	shiftR_288_by_30(a);
	while (1)
	{
		matrix[0] = matrix[3] = 1;
		matrix[1] = matrix[2] = 0;
		_val = val[0];
		_modp = modp[0];
		index = __ffs(_val | 0x40000000) - 1;
		APPLY_DIV_SHIFT();
		cnt = 30 - index;
		while (cnt > 0)
		{
			if (kbnt < 0)
				DO_INV_STEP();
			mx = (kbnt + 1 < cnt) ? 31 - kbnt : 32 - cnt;
			i32 mul = (-_modp * _val) & 7;
			mul &= 0xFFFFFFFF >> mx;
			_val += _modp * mul;
			matrix[2] += matrix[0] * mul;
			matrix[3] += matrix[1] * mul;
			index = __ffs(_val | (1 << cnt)) - 1;
			APPLY_DIV_SHIFT();
			cnt -= index;
		}
		mul_288_by_i32(tmp[0], modp, matrix[0]);
		mul_288_by_i32(tmp[1], val, matrix[1]);
		mul_288_by_i32(tmp[2], modp, matrix[2]);
		mul_288_by_i32(tmp[3], val, matrix[3]);
		add_288(modp, tmp[0], tmp[1]);
		shiftR_288_by_30(modp);
		add_288(val, tmp[2], tmp[3]);
		shiftR_288_by_30(val);
		mul_288_by_i32(tmp[0], res, matrix[0]);
		mul_288_by_i32(tmp[1], a, matrix[1]);

		if ((val[0] | val[1] | val[2] | val[3] | val[4] | val[5] | val[6] | val[7]) == 0)
			break;

		mul_288_by_i32(tmp[2], res, matrix[2]);
		mul_288_by_i32(tmp[3], a, matrix[3]);
		mul_P_by_32(res, ((tmp[0][0] + tmp[1][0]) * 0xD2253531) & 0x3FFFFFFF);
		add_288(res, res, tmp[0]);
		add_288(res, res, tmp[1]);
		shiftR_288_by_30(res);
		mul_P_by_32(a, ((tmp[2][0] + tmp[3][0]) * 0xD2253531) & 0x3FFFFFFF);
		add_288(a, a, tmp[2]);
		add_288(a, a, tmp[3]);	
		shiftR_288_by_30(a);
	}
	mul_P_by_32(res, ((tmp[0][0] + tmp[1][0]) * 0xD2253531) & 0x3FFFFFFF);
	add_288(res, res, tmp[0]);
	add_288(res, res, tmp[1]);
	shiftR_288_by_30(res);
	if ((int)modp[8] < 0)
		neg_288(res);	
	while ((int)res[8] < 0)
		add_288_P(res);
	while ((int)res[8] > 0)
		sub_288_P(res);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Turbo-PTX 32-bit inline PTX secp256k1 field arithmetic & GPU-scope memory primitives
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__device__ __forceinline__ void Copy256_u32(u32 dst[8], const u32 src[8])
{
	dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
	dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

__device__ __forceinline__ u32 ld_acquire_gpu_u32(const u32* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
	u32 val;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"((unsigned long long)(ptr)) : "memory");
	return val;
#else
	u32 val = *(const volatile u32*)ptr;
	__threadfence();
	return val;
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(u32* ptr, u32 val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
	asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"((unsigned long long)(ptr)), "r"(val) : "memory");
#else
	__threadfence();
	*(volatile u32*)ptr = val;
#endif
}

__device__ __forceinline__ void atom_release_gpu_or_u32(u32* ptr, u32 val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
	u32 old;
	asm volatile("atom.release.gpu.global.or.b32 %0, [%1], %2;"
		: "=r"(old) : "l"((unsigned long long)(ptr)), "r"(val) : "memory");
	(void)old;
#else
	__threadfence();
	atomicOr(ptr, val);
#endif
}

__device__ __forceinline__ void ld_cg_256(u32 dst[8], const u32* ptr)
{
	asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
		: "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
		: "l"((unsigned long long)(ptr)) : "memory");
	asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
		: "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7])
		: "l"((unsigned long long)(ptr + 4)) : "memory");
}

__device__ __forceinline__ void st_cg_256(u32* ptr, const u32 src[8])
{
	asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
		:: "l"((unsigned long long)(ptr)), "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]) : "memory");
	asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
		:: "l"((unsigned long long)(ptr + 4)), "r"(src[4]), "r"(src[5]), "r"(src[6]), "r"(src[7]) : "memory");
}

// Canonicalize r in [0, 2^256-1] into [0, P-1]. Fast path (r[7] != 0xFFFFFFFF) is 1 compare (prob 1 - 2^-32).
__device__ __forceinline__ void CanonP_PTX(u32 r[8])
{
	if (__builtin_expect(r[7] == 0xFFFFFFFFu, 0))
	{
		if ((r[6] & r[5] & r[4] & r[3] & r[2]) == 0xFFFFFFFFu &&
			(r[1] > 0xFFFFFFFEu || (r[1] == 0xFFFFFFFEu && r[0] >= 0xFFFFFC2Fu)))
		{
			asm(
				"add.cc.u32  %0, %0, 0x3D1;\n\t"
				"addc.cc.u32 %1, %1, 1;\n\t"
				"addc.cc.u32 %2, %2, 0;\n\t"
				"addc.cc.u32 %3, %3, 0;\n\t"
				"addc.cc.u32 %4, %4, 0;\n\t"
				"addc.cc.u32 %5, %5, 0;\n\t"
				"addc.cc.u32 %6, %6, 0;\n\t"
				"addc.u32    %7, %7, 0;\n\t"
				: "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]),
				  "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7])
			);
		}
	}
}

// Branchless single-block 32-bit PTX: r = (a - b) mod P for a, b in [0, P-1].
// Uses internal .reg s0..s7 written to %0..%7 only at exit (zero input/output aliasing risk).
__device__ __forceinline__ void SubModP_PTX(u32 r[8], const u32 a[8], const u32 b[8])
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, brw, c0, c1;\n\t"
		"sub.cc.u32  s0, %8,  %16;\n\t"
		"subc.cc.u32 s1, %9,  %17;\n\t"
		"subc.cc.u32 s2, %10, %18;\n\t"
		"subc.cc.u32 s3, %11, %19;\n\t"
		"subc.cc.u32 s4, %12, %20;\n\t"
		"subc.cc.u32 s5, %13, %21;\n\t"
		"subc.cc.u32 s6, %14, %22;\n\t"
		"subc.cc.u32 s7, %15, %23;\n\t"
		"subc.u32    brw, 0, 0;\n\t"
		"and.b32     c0, brw, 0x3D1;\n\t"
		"and.b32     c1, brw, 1;\n\t"
		"sub.cc.u32  %0, s0, c0;\n\t"
		"subc.cc.u32 %1, s1, c1;\n\t"
		"subc.cc.u32 %2, s2, 0;\n\t"
		"subc.cc.u32 %3, s3, 0;\n\t"
		"subc.cc.u32 %4, s4, 0;\n\t"
		"subc.cc.u32 %5, s5, 0;\n\t"
		"subc.cc.u32 %6, s6, 0;\n\t"
		"subc.u32    %7, s7, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		  "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
}

// Single-block 32-bit PTX: r = (a + b) mod P for a, b in [0, P-1].
__device__ __forceinline__ void AddModP_PTX(u32 r[8], const u32 a[8], const u32 b[8])
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, cf, c0;\n\t"
		"add.cc.u32  s0, %8,  %16;\n\t"
		"addc.cc.u32 s1, %9,  %17;\n\t"
		"addc.cc.u32 s2, %10, %18;\n\t"
		"addc.cc.u32 s3, %11, %19;\n\t"
		"addc.cc.u32 s4, %12, %20;\n\t"
		"addc.cc.u32 s5, %13, %21;\n\t"
		"addc.cc.u32 s6, %14, %22;\n\t"
		"addc.cc.u32 s7, %15, %23;\n\t"
		"addc.u32    cf, 0, 0;\n\t"
		"mul.lo.u32  c0, cf, 0x3D1;\n\t"
		"add.cc.u32  %0, s0, c0;\n\t"
		"addc.cc.u32 %1, s1, cf;\n\t"
		"addc.cc.u32 %2, s2, 0;\n\t"
		"addc.cc.u32 %3, s3, 0;\n\t"
		"addc.cc.u32 %4, s4, 0;\n\t"
		"addc.cc.u32 %5, s5, 0;\n\t"
		"addc.cc.u32 %6, s6, 0;\n\t"
		"addc.u32    %7, s7, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		  "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
	CanonP_PTX(r);
}

// Single-block 32-bit PTX: r = (-a) mod P for a in [0, P-1].
__device__ __forceinline__ void NegModP_PTX(u32 r[8], const u32 a[8])
{
	if ((a[0] | a[1] | a[2] | a[3] | a[4] | a[5] | a[6] | a[7]) == 0u)
	{
		r[0] = r[1] = r[2] = r[3] = r[4] = r[5] = r[6] = r[7] = 0u;
		return;
	}
	u32 r0, r1, r2, r3, r4, r5, r6, r7;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7;\n\t"
		"sub.cc.u32  s0, 0xFFFFFC2F, %8;\n\t"
		"subc.cc.u32 s1, 0xFFFFFFFE, %9;\n\t"
		"subc.cc.u32 s2, 0xFFFFFFFF, %10;\n\t"
		"subc.cc.u32 s3, 0xFFFFFFFF, %11;\n\t"
		"subc.cc.u32 s4, 0xFFFFFFFF, %12;\n\t"
		"subc.cc.u32 s5, 0xFFFFFFFF, %13;\n\t"
		"subc.cc.u32 s6, 0xFFFFFFFF, %14;\n\t"
		"subc.u32    s7, 0xFFFFFFFF, %15;\n\t"
		"mov.u32 %0, s0; mov.u32 %1, s1; mov.u32 %2, s2; mov.u32 %3, s3;\n\t"
		"mov.u32 %4, s4; mov.u32 %5, s5; mov.u32 %6, s6; mov.u32 %7, s7;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
}

// Compute 9-limb unsigned ad[0..8] = 2*P - x1 - x2 (ad[8] in {0, 1}) for x1, x2 in [0, P-1].
__device__ __forceinline__ void Calc2PMinusX1MinusX2_PTX(u32 ad[9], const u32 x1[8], const u32 x2[8])
{
	u32 d0, d1, d2, d3, d4, d5, d6, d7, d8;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, s8;\n\t"
		"sub.cc.u32  s0, 0xFFFFF85E, %9;\n\t"
		"subc.cc.u32 s1, 0xFFFFFFFD, %10;\n\t"
		"subc.cc.u32 s2, 0xFFFFFFFF, %11;\n\t"
		"subc.cc.u32 s3, 0xFFFFFFFF, %12;\n\t"
		"subc.cc.u32 s4, 0xFFFFFFFF, %13;\n\t"
		"subc.cc.u32 s5, 0xFFFFFFFF, %14;\n\t"
		"subc.cc.u32 s6, 0xFFFFFFFF, %15;\n\t"
		"subc.cc.u32 s7, 0xFFFFFFFF, %16;\n\t"
		"subc.u32    s8, 1, 0;\n\t"
		"sub.cc.u32  s0, s0, %17;\n\t"
		"subc.cc.u32 s1, s1, %18;\n\t"
		"subc.cc.u32 s2, s2, %19;\n\t"
		"subc.cc.u32 s3, s3, %20;\n\t"
		"subc.cc.u32 s4, s4, %21;\n\t"
		"subc.cc.u32 s5, s5, %22;\n\t"
		"subc.cc.u32 s6, s6, %23;\n\t"
		"subc.cc.u32 s7, s7, %24;\n\t"
		"subc.u32    s8, s8, 0;\n\t"
		"mov.u32 %0, s0; mov.u32 %1, s1; mov.u32 %2, s2; mov.u32 %3, s3;\n\t"
		"mov.u32 %4, s4; mov.u32 %5, s5; mov.u32 %6, s6; mov.u32 %7, s7; mov.u32 %8, s8;\n\t"
		"}\n\t"
		: "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3),
		  "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7), "=r"(d8)
		: "r"(x1[0]), "r"(x1[1]), "r"(x1[2]), "r"(x1[3]),
		  "r"(x1[4]), "r"(x1[5]), "r"(x1[6]), "r"(x1[7]),
		  "r"(x2[0]), "r"(x2[1]), "r"(x2[2]), "r"(x2[3]),
		  "r"(x2[4]), "r"(x2[5]), "r"(x2[6]), "r"(x2[7])
	);
	ad[0] = d0; ad[1] = d1; ad[2] = d2; ad[3] = d3;
	ad[4] = d4; ad[5] = d5; ad[6] = d6; ad[7] = d7; ad[8] = d8;
}

// Single-block branchless 32-bit inline PTX: r = (a * b) mod P in [0, 2^256-1] (73 IMAD.WIDE, 0 branches).
// All accumulation uses internal .reg s0..s15; outputs %0..%7 written only at exit (zero aliasing risk).
__device__ __forceinline__ void MulModP_PTX(u32 r[8], const u32 a[8], const u32 b[8])
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7;\n\t"
		".reg .u32 s8, s9, s10, s11, s12, s13, s14, s15, cn, t8, t9, mid, cA, cf, c0;\n\t"
		// Row 0: a[0] * b[0..7]
		"mul.lo.u32     s0, %8, %16;\n\t"
		"mul.hi.u32     s1, %8, %16;\n\t"
		"mul.lo.u32     s2, %8, %18;\n\t"
		"mul.hi.u32     s3, %8, %18;\n\t"
		"mul.lo.u32     s4, %8, %20;\n\t"
		"mul.hi.u32     s5, %8, %20;\n\t"
		"mul.lo.u32     s6, %8, %22;\n\t"
		"mul.hi.u32     s7, %8, %22;\n\t"
		"mad.lo.cc.u32  s1, %8, %17, s1;\n\t"
		"madc.hi.cc.u32 s2, %8, %17, s2;\n\t"
		"madc.lo.cc.u32 s3, %8, %19, s3;\n\t"
		"madc.hi.cc.u32 s4, %8, %19, s4;\n\t"
		"madc.lo.cc.u32 s5, %8, %21, s5;\n\t"
		"madc.hi.cc.u32 s6, %8, %21, s6;\n\t"
		"madc.lo.cc.u32 s7, %8, %23, s7;\n\t"
		"madc.hi.u32    s8, %8, %23, 0;\n\t"
		// Row 1: a[1] * b[0..7]
		"mad.lo.cc.u32  s1, %9, %16, s1;\n\t"
		"madc.hi.cc.u32 s2, %9, %16, s2;\n\t"
		"madc.lo.cc.u32 s3, %9, %18, s3;\n\t"
		"madc.hi.cc.u32 s4, %9, %18, s4;\n\t"
		"madc.lo.cc.u32 s5, %9, %20, s5;\n\t"
		"madc.hi.cc.u32 s6, %9, %20, s6;\n\t"
		"madc.lo.cc.u32 s7, %9, %22, s7;\n\t"
		"madc.hi.cc.u32 s8, %9, %22, s8;\n\t"
		"addc.u32       s9, 0, 0;\n\t"
		"mad.lo.cc.u32  s2, %9, %17, s2;\n\t"
		"madc.hi.cc.u32 s3, %9, %17, s3;\n\t"
		"madc.lo.cc.u32 s4, %9, %19, s4;\n\t"
		"madc.hi.cc.u32 s5, %9, %19, s5;\n\t"
		"madc.lo.cc.u32 s6, %9, %21, s6;\n\t"
		"madc.hi.cc.u32 s7, %9, %21, s7;\n\t"
		"madc.lo.cc.u32 s8, %9, %23, s8;\n\t"
		"madc.hi.cc.u32 s9, %9, %23, s9;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 2: a[2] * b[0..7]
		"mad.lo.cc.u32  s2, %10, %16, s2;\n\t"
		"madc.hi.cc.u32 s3, %10, %16, s3;\n\t"
		"madc.lo.cc.u32 s4, %10, %18, s4;\n\t"
		"madc.hi.cc.u32 s5, %10, %18, s5;\n\t"
		"madc.lo.cc.u32 s6, %10, %20, s6;\n\t"
		"madc.hi.cc.u32 s7, %10, %20, s7;\n\t"
		"madc.lo.cc.u32 s8, %10, %22, s8;\n\t"
		"madc.hi.cc.u32 s9, %10, %22, s9;\n\t"
		"addc.u32       s10, cn, 0;\n\t"
		"mad.lo.cc.u32  s3, %10, %17, s3;\n\t"
		"madc.hi.cc.u32 s4, %10, %17, s4;\n\t"
		"madc.lo.cc.u32 s5, %10, %19, s5;\n\t"
		"madc.hi.cc.u32 s6, %10, %19, s6;\n\t"
		"madc.lo.cc.u32 s7, %10, %21, s7;\n\t"
		"madc.hi.cc.u32 s8, %10, %21, s8;\n\t"
		"madc.lo.cc.u32 s9, %10, %23, s9;\n\t"
		"madc.hi.cc.u32 s10, %10, %23, s10;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 3: a[3] * b[0..7]
		"mad.lo.cc.u32  s3, %11, %16, s3;\n\t"
		"madc.hi.cc.u32 s4, %11, %16, s4;\n\t"
		"madc.lo.cc.u32 s5, %11, %18, s5;\n\t"
		"madc.hi.cc.u32 s6, %11, %18, s6;\n\t"
		"madc.lo.cc.u32 s7, %11, %20, s7;\n\t"
		"madc.hi.cc.u32 s8, %11, %20, s8;\n\t"
		"madc.lo.cc.u32 s9, %11, %22, s9;\n\t"
		"madc.hi.cc.u32 s10, %11, %22, s10;\n\t"
		"addc.u32       s11, cn, 0;\n\t"
		"mad.lo.cc.u32  s4, %11, %17, s4;\n\t"
		"madc.hi.cc.u32 s5, %11, %17, s5;\n\t"
		"madc.lo.cc.u32 s6, %11, %19, s6;\n\t"
		"madc.hi.cc.u32 s7, %11, %19, s7;\n\t"
		"madc.lo.cc.u32 s8, %11, %21, s8;\n\t"
		"madc.hi.cc.u32 s9, %11, %21, s9;\n\t"
		"madc.lo.cc.u32 s10, %11, %23, s10;\n\t"
		"madc.hi.cc.u32 s11, %11, %23, s11;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 4: a[4] * b[0..7]
		"mad.lo.cc.u32  s4, %12, %16, s4;\n\t"
		"madc.hi.cc.u32 s5, %12, %16, s5;\n\t"
		"madc.lo.cc.u32 s6, %12, %18, s6;\n\t"
		"madc.hi.cc.u32 s7, %12, %18, s7;\n\t"
		"madc.lo.cc.u32 s8, %12, %20, s8;\n\t"
		"madc.hi.cc.u32 s9, %12, %20, s9;\n\t"
		"madc.lo.cc.u32 s10, %12, %22, s10;\n\t"
		"madc.hi.cc.u32 s11, %12, %22, s11;\n\t"
		"addc.u32       s12, cn, 0;\n\t"
		"mad.lo.cc.u32  s5, %12, %17, s5;\n\t"
		"madc.hi.cc.u32 s6, %12, %17, s6;\n\t"
		"madc.lo.cc.u32 s7, %12, %19, s7;\n\t"
		"madc.hi.cc.u32 s8, %12, %19, s8;\n\t"
		"madc.lo.cc.u32 s9, %12, %21, s9;\n\t"
		"madc.hi.cc.u32 s10, %12, %21, s10;\n\t"
		"madc.lo.cc.u32 s11, %12, %23, s11;\n\t"
		"madc.hi.cc.u32 s12, %12, %23, s12;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 5: a[5] * b[0..7]
		"mad.lo.cc.u32  s5, %13, %16, s5;\n\t"
		"madc.hi.cc.u32 s6, %13, %16, s6;\n\t"
		"madc.lo.cc.u32 s7, %13, %18, s7;\n\t"
		"madc.hi.cc.u32 s8, %13, %18, s8;\n\t"
		"madc.lo.cc.u32 s9, %13, %20, s9;\n\t"
		"madc.hi.cc.u32 s10, %13, %20, s10;\n\t"
		"madc.lo.cc.u32 s11, %13, %22, s11;\n\t"
		"madc.hi.cc.u32 s12, %13, %22, s12;\n\t"
		"addc.u32       s13, cn, 0;\n\t"
		"mad.lo.cc.u32  s6, %13, %17, s6;\n\t"
		"madc.hi.cc.u32 s7, %13, %17, s7;\n\t"
		"madc.lo.cc.u32 s8, %13, %19, s8;\n\t"
		"madc.hi.cc.u32 s9, %13, %19, s9;\n\t"
		"madc.lo.cc.u32 s10, %13, %21, s10;\n\t"
		"madc.hi.cc.u32 s11, %13, %21, s11;\n\t"
		"madc.lo.cc.u32 s12, %13, %23, s12;\n\t"
		"madc.hi.cc.u32 s13, %13, %23, s13;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 6: a[6] * b[0..7]
		"mad.lo.cc.u32  s6, %14, %16, s6;\n\t"
		"madc.hi.cc.u32 s7, %14, %16, s7;\n\t"
		"madc.lo.cc.u32 s8, %14, %18, s8;\n\t"
		"madc.hi.cc.u32 s9, %14, %18, s9;\n\t"
		"madc.lo.cc.u32 s10, %14, %20, s10;\n\t"
		"madc.hi.cc.u32 s11, %14, %20, s11;\n\t"
		"madc.lo.cc.u32 s12, %14, %22, s12;\n\t"
		"madc.hi.cc.u32 s13, %14, %22, s13;\n\t"
		"addc.u32       s14, cn, 0;\n\t"
		"mad.lo.cc.u32  s7, %14, %17, s7;\n\t"
		"madc.hi.cc.u32 s8, %14, %17, s8;\n\t"
		"madc.lo.cc.u32 s9, %14, %19, s9;\n\t"
		"madc.hi.cc.u32 s10, %14, %19, s10;\n\t"
		"madc.lo.cc.u32 s11, %14, %21, s11;\n\t"
		"madc.hi.cc.u32 s12, %14, %21, s12;\n\t"
		"madc.lo.cc.u32 s13, %14, %23, s13;\n\t"
		"madc.hi.cc.u32 s14, %14, %23, s14;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 7: a[7] * b[0..7]
		"mad.lo.cc.u32  s7, %15, %16, s7;\n\t"
		"madc.hi.cc.u32 s8, %15, %16, s8;\n\t"
		"madc.lo.cc.u32 s9, %15, %18, s9;\n\t"
		"madc.hi.cc.u32 s10, %15, %18, s10;\n\t"
		"madc.lo.cc.u32 s11, %15, %20, s11;\n\t"
		"madc.hi.cc.u32 s12, %15, %20, s12;\n\t"
		"madc.lo.cc.u32 s13, %15, %22, s13;\n\t"
		"madc.hi.cc.u32 s14, %15, %22, s14;\n\t"
		"addc.u32       s15, cn, 0;\n\t"
		"mad.lo.cc.u32  s8, %15, %17, s8;\n\t"
		"madc.hi.cc.u32 s9, %15, %17, s9;\n\t"
		"madc.lo.cc.u32 s10, %15, %19, s10;\n\t"
		"madc.hi.cc.u32 s11, %15, %19, s11;\n\t"
		"madc.lo.cc.u32 s12, %15, %21, s12;\n\t"
		"madc.hi.cc.u32 s13, %15, %21, s13;\n\t"
		"madc.lo.cc.u32 s14, %15, %23, s14;\n\t"
		"madc.hi.u32    s15, %15, %23, s15;\n\t"
		// Secp256k1 9-IMAD reduction + branchless final carry fold
		"mad.lo.cc.u32  s0, s8,  0x3D1, s0;\n\t"
		"madc.hi.cc.u32 s1, s8,  0x3D1, s1;\n\t"
		"madc.lo.cc.u32 s2, s10, 0x3D1, s2;\n\t"
		"madc.hi.cc.u32 s3, s10, 0x3D1, s3;\n\t"
		"madc.lo.cc.u32 s4, s12, 0x3D1, s4;\n\t"
		"madc.hi.cc.u32 s5, s12, 0x3D1, s5;\n\t"
		"madc.lo.cc.u32 s6, s14, 0x3D1, s6;\n\t"
		"madc.hi.cc.u32 s7, s14, 0x3D1, s7;\n\t"
		"addc.u32       t8, 0, 0;\n\t"
		"mad.lo.cc.u32  s1, s9,  0x3D1, s1;\n\t"
		"madc.hi.cc.u32 s2, s9,  0x3D1, s2;\n\t"
		"madc.lo.cc.u32 s3, s11, 0x3D1, s3;\n\t"
		"madc.hi.cc.u32 s4, s11, 0x3D1, s4;\n\t"
		"madc.lo.cc.u32 s5, s13, 0x3D1, s5;\n\t"
		"madc.hi.cc.u32 s6, s13, 0x3D1, s6;\n\t"
		"madc.lo.cc.u32 s7, s15, 0x3D1, s7;\n\t"
		"madc.hi.u32    t8, s15, 0x3D1, t8;\n\t"
		"add.cc.u32     s1, s1, s8;\n\t"
		"addc.cc.u32    s2, s2, s9;\n\t"
		"addc.cc.u32    s3, s3, s10;\n\t"
		"addc.cc.u32    s4, s4, s11;\n\t"
		"addc.cc.u32    s5, s5, s12;\n\t"
		"addc.cc.u32    s6, s6, s13;\n\t"
		"addc.cc.u32    s7, s7, s14;\n\t"
		"addc.cc.u32    t8, t8, s15;\n\t"
		"addc.u32       t9, 0, 0;\n\t"
		"mad.lo.cc.u32  s0, t8, 0x3D1, s0;\n\t"
		"madc.hi.cc.u32 s1, t8, 0x3D1, s1;\n\t"
		"addc.u32       cA, t9, 0;\n\t"
		"mad.lo.u32     mid, t9, 0x3D1, t8;\n\t"
		"add.cc.u32     s1, s1, mid;\n\t"
		"addc.cc.u32    s2, s2, cA;\n\t"
		"addc.cc.u32    s3, s3, 0;\n\t"
		"addc.cc.u32    s4, s4, 0;\n\t"
		"addc.cc.u32    s5, s5, 0;\n\t"
		"addc.cc.u32    s6, s6, 0;\n\t"
		"addc.cc.u32    s7, s7, 0;\n\t"
		"addc.u32       cf, 0, 0;\n\t"
		"mul.lo.u32     c0, cf, 0x3D1;\n\t"
		"add.cc.u32     %0, s0, c0;\n\t"
		"addc.cc.u32    %1, s1, cf;\n\t"
		"addc.cc.u32    %2, s2, 0;\n\t"
		"addc.cc.u32    %3, s3, 0;\n\t"
		"addc.cc.u32    %4, s4, 0;\n\t"
		"addc.cc.u32    %5, s5, 0;\n\t"
		"addc.cc.u32    %6, s6, 0;\n\t"
		"addc.u32       %7, s7, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		  "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
}

// Single-block branchless 32-bit inline PTX: r = (a * b + add) mod P in [0, 2^256-1] (73 IMAD.WIDE, 0 branches).
__device__ __forceinline__ void MadModP_PTX(u32 r[8], const u32 a[8], const u32 b[8], const u32 add[8])
{
	u32 r0 = add[0], r1 = add[1], r2 = add[2], r3 = add[3];
	u32 r4 = add[4], r5 = add[5], r6 = add[6], r7 = add[7];
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7;\n\t"
		".reg .u32 s8, s9, s10, s11, s12, s13, s14, s15, cn, t8, t9, mid, cA, cf, c0;\n\t"
		"mov.u32 s0, %0; mov.u32 s1, %1; mov.u32 s2, %2; mov.u32 s3, %3;\n\t"
		"mov.u32 s4, %4; mov.u32 s5, %5; mov.u32 s6, %6; mov.u32 s7, %7;\n\t"
		// Row 0: a[0] * b[0..7] + add[0..7]
		"mad.lo.cc.u32  s0, %8, %16, s0;\n\t"
		"madc.hi.cc.u32 s1, %8, %16, s1;\n\t"
		"madc.lo.cc.u32 s2, %8, %18, s2;\n\t"
		"madc.hi.cc.u32 s3, %8, %18, s3;\n\t"
		"madc.lo.cc.u32 s4, %8, %20, s4;\n\t"
		"madc.hi.cc.u32 s5, %8, %20, s5;\n\t"
		"madc.lo.cc.u32 s6, %8, %22, s6;\n\t"
		"madc.hi.cc.u32 s7, %8, %22, s7;\n\t"
		"addc.u32       s8, 0, 0;\n\t"
		"mad.lo.cc.u32  s1, %8, %17, s1;\n\t"
		"madc.hi.cc.u32 s2, %8, %17, s2;\n\t"
		"madc.lo.cc.u32 s3, %8, %19, s3;\n\t"
		"madc.hi.cc.u32 s4, %8, %19, s4;\n\t"
		"madc.lo.cc.u32 s5, %8, %21, s5;\n\t"
		"madc.hi.cc.u32 s6, %8, %21, s6;\n\t"
		"madc.lo.cc.u32 s7, %8, %23, s7;\n\t"
		"madc.hi.cc.u32 s8, %8, %23, s8;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 1: a[1] * b[0..7]
		"mad.lo.cc.u32  s1, %9, %16, s1;\n\t"
		"madc.hi.cc.u32 s2, %9, %16, s2;\n\t"
		"madc.lo.cc.u32 s3, %9, %18, s3;\n\t"
		"madc.hi.cc.u32 s4, %9, %18, s4;\n\t"
		"madc.lo.cc.u32 s5, %9, %20, s5;\n\t"
		"madc.hi.cc.u32 s6, %9, %20, s6;\n\t"
		"madc.lo.cc.u32 s7, %9, %22, s7;\n\t"
		"madc.hi.cc.u32 s8, %9, %22, s8;\n\t"
		"addc.u32       s9, cn, 0;\n\t"
		"mad.lo.cc.u32  s2, %9, %17, s2;\n\t"
		"madc.hi.cc.u32 s3, %9, %17, s3;\n\t"
		"madc.lo.cc.u32 s4, %9, %19, s4;\n\t"
		"madc.hi.cc.u32 s5, %9, %19, s5;\n\t"
		"madc.lo.cc.u32 s6, %9, %21, s6;\n\t"
		"madc.hi.cc.u32 s7, %9, %21, s7;\n\t"
		"madc.lo.cc.u32 s8, %9, %23, s8;\n\t"
		"madc.hi.cc.u32 s9, %9, %23, s9;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 2: a[2] * b[0..7]
		"mad.lo.cc.u32  s2, %10, %16, s2;\n\t"
		"madc.hi.cc.u32 s3, %10, %16, s3;\n\t"
		"madc.lo.cc.u32 s4, %10, %18, s4;\n\t"
		"madc.hi.cc.u32 s5, %10, %18, s5;\n\t"
		"madc.lo.cc.u32 s6, %10, %20, s6;\n\t"
		"madc.hi.cc.u32 s7, %10, %20, s7;\n\t"
		"madc.lo.cc.u32 s8, %10, %22, s8;\n\t"
		"madc.hi.cc.u32 s9, %10, %22, s9;\n\t"
		"addc.u32       s10, cn, 0;\n\t"
		"mad.lo.cc.u32  s3, %10, %17, s3;\n\t"
		"madc.hi.cc.u32 s4, %10, %17, s4;\n\t"
		"madc.lo.cc.u32 s5, %10, %19, s5;\n\t"
		"madc.hi.cc.u32 s6, %10, %19, s6;\n\t"
		"madc.lo.cc.u32 s7, %10, %21, s7;\n\t"
		"madc.hi.cc.u32 s8, %10, %21, s8;\n\t"
		"madc.lo.cc.u32 s9, %10, %23, s9;\n\t"
		"madc.hi.cc.u32 s10, %10, %23, s10;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 3: a[3] * b[0..7]
		"mad.lo.cc.u32  s3, %11, %16, s3;\n\t"
		"madc.hi.cc.u32 s4, %11, %16, s4;\n\t"
		"madc.lo.cc.u32 s5, %11, %18, s5;\n\t"
		"madc.hi.cc.u32 s6, %11, %18, s6;\n\t"
		"madc.lo.cc.u32 s7, %11, %20, s7;\n\t"
		"madc.hi.cc.u32 s8, %11, %20, s8;\n\t"
		"madc.lo.cc.u32 s9, %11, %22, s9;\n\t"
		"madc.hi.cc.u32 s10, %11, %22, s10;\n\t"
		"addc.u32       s11, cn, 0;\n\t"
		"mad.lo.cc.u32  s4, %11, %17, s4;\n\t"
		"madc.hi.cc.u32 s5, %11, %17, s5;\n\t"
		"madc.lo.cc.u32 s6, %11, %19, s6;\n\t"
		"madc.hi.cc.u32 s7, %11, %19, s7;\n\t"
		"madc.lo.cc.u32 s8, %11, %21, s8;\n\t"
		"madc.hi.cc.u32 s9, %11, %21, s9;\n\t"
		"madc.lo.cc.u32 s10, %11, %23, s10;\n\t"
		"madc.hi.cc.u32 s11, %11, %23, s11;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 4: a[4] * b[0..7]
		"mad.lo.cc.u32  s4, %12, %16, s4;\n\t"
		"madc.hi.cc.u32 s5, %12, %16, s5;\n\t"
		"madc.lo.cc.u32 s6, %12, %18, s6;\n\t"
		"madc.hi.cc.u32 s7, %12, %18, s7;\n\t"
		"madc.lo.cc.u32 s8, %12, %20, s8;\n\t"
		"madc.hi.cc.u32 s9, %12, %20, s9;\n\t"
		"madc.lo.cc.u32 s10, %12, %22, s10;\n\t"
		"madc.hi.cc.u32 s11, %12, %22, s11;\n\t"
		"addc.u32       s12, cn, 0;\n\t"
		"mad.lo.cc.u32  s5, %12, %17, s5;\n\t"
		"madc.hi.cc.u32 s6, %12, %17, s6;\n\t"
		"madc.lo.cc.u32 s7, %12, %19, s7;\n\t"
		"madc.hi.cc.u32 s8, %12, %19, s8;\n\t"
		"madc.lo.cc.u32 s9, %12, %21, s9;\n\t"
		"madc.hi.cc.u32 s10, %12, %21, s10;\n\t"
		"madc.lo.cc.u32 s11, %12, %23, s11;\n\t"
		"madc.hi.cc.u32 s12, %12, %23, s12;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 5: a[5] * b[0..7]
		"mad.lo.cc.u32  s5, %13, %16, s5;\n\t"
		"madc.hi.cc.u32 s6, %13, %16, s6;\n\t"
		"madc.lo.cc.u32 s7, %13, %18, s7;\n\t"
		"madc.hi.cc.u32 s8, %13, %18, s8;\n\t"
		"madc.lo.cc.u32 s9, %13, %20, s9;\n\t"
		"madc.hi.cc.u32 s10, %13, %20, s10;\n\t"
		"madc.lo.cc.u32 s11, %13, %22, s11;\n\t"
		"madc.hi.cc.u32 s12, %13, %22, s12;\n\t"
		"addc.u32       s13, cn, 0;\n\t"
		"mad.lo.cc.u32  s6, %13, %17, s6;\n\t"
		"madc.hi.cc.u32 s7, %13, %17, s7;\n\t"
		"madc.lo.cc.u32 s8, %13, %19, s8;\n\t"
		"madc.hi.cc.u32 s9, %13, %19, s9;\n\t"
		"madc.lo.cc.u32 s10, %13, %21, s10;\n\t"
		"madc.hi.cc.u32 s11, %13, %21, s11;\n\t"
		"madc.lo.cc.u32 s12, %13, %23, s12;\n\t"
		"madc.hi.cc.u32 s13, %13, %23, s13;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 6: a[6] * b[0..7]
		"mad.lo.cc.u32  s6, %14, %16, s6;\n\t"
		"madc.hi.cc.u32 s7, %14, %16, s7;\n\t"
		"madc.lo.cc.u32 s8, %14, %18, s8;\n\t"
		"madc.hi.cc.u32 s9, %14, %18, s9;\n\t"
		"madc.lo.cc.u32 s10, %14, %20, s10;\n\t"
		"madc.hi.cc.u32 s11, %14, %20, s11;\n\t"
		"madc.lo.cc.u32 s12, %14, %22, s12;\n\t"
		"madc.hi.cc.u32 s13, %14, %22, s13;\n\t"
		"addc.u32       s14, cn, 0;\n\t"
		"mad.lo.cc.u32  s7, %14, %17, s7;\n\t"
		"madc.hi.cc.u32 s8, %14, %17, s8;\n\t"
		"madc.lo.cc.u32 s9, %14, %19, s9;\n\t"
		"madc.hi.cc.u32 s10, %14, %19, s10;\n\t"
		"madc.lo.cc.u32 s11, %14, %21, s11;\n\t"
		"madc.hi.cc.u32 s12, %14, %21, s12;\n\t"
		"madc.lo.cc.u32 s13, %14, %23, s13;\n\t"
		"madc.hi.cc.u32 s14, %14, %23, s14;\n\t"
		"addc.u32       cn, 0, 0;\n\t"
		// Row 7: a[7] * b[0..7]
		"mad.lo.cc.u32  s7, %15, %16, s7;\n\t"
		"madc.hi.cc.u32 s8, %15, %16, s8;\n\t"
		"madc.lo.cc.u32 s9, %15, %18, s9;\n\t"
		"madc.hi.cc.u32 s10, %15, %18, s10;\n\t"
		"madc.lo.cc.u32 s11, %15, %20, s11;\n\t"
		"madc.hi.cc.u32 s12, %15, %20, s12;\n\t"
		"madc.lo.cc.u32 s13, %15, %22, s13;\n\t"
		"madc.hi.cc.u32 s14, %15, %22, s14;\n\t"
		"addc.u32       s15, cn, 0;\n\t"
		"mad.lo.cc.u32  s8, %15, %17, s8;\n\t"
		"madc.hi.cc.u32 s9, %15, %17, s9;\n\t"
		"madc.lo.cc.u32 s10, %15, %19, s10;\n\t"
		"madc.hi.cc.u32 s11, %15, %19, s11;\n\t"
		"madc.lo.cc.u32 s12, %15, %21, s12;\n\t"
		"madc.hi.cc.u32 s13, %15, %21, s13;\n\t"
		"madc.lo.cc.u32 s14, %15, %23, s14;\n\t"
		"madc.hi.u32    s15, %15, %23, s15;\n\t"
		// Secp256k1 9-IMAD reduction + branchless final carry fold
		"mad.lo.cc.u32  s0, s8,  0x3D1, s0;\n\t"
		"madc.hi.cc.u32 s1, s8,  0x3D1, s1;\n\t"
		"madc.lo.cc.u32 s2, s10, 0x3D1, s2;\n\t"
		"madc.hi.cc.u32 s3, s10, 0x3D1, s3;\n\t"
		"madc.lo.cc.u32 s4, s12, 0x3D1, s4;\n\t"
		"madc.hi.cc.u32 s5, s12, 0x3D1, s5;\n\t"
		"madc.lo.cc.u32 s6, s14, 0x3D1, s6;\n\t"
		"madc.hi.cc.u32 s7, s14, 0x3D1, s7;\n\t"
		"addc.u32       t8, 0, 0;\n\t"
		"mad.lo.cc.u32  s1, s9,  0x3D1, s1;\n\t"
		"madc.hi.cc.u32 s2, s9,  0x3D1, s2;\n\t"
		"madc.lo.cc.u32 s3, s11, 0x3D1, s3;\n\t"
		"madc.hi.cc.u32 s4, s11, 0x3D1, s4;\n\t"
		"madc.lo.cc.u32 s5, s13, 0x3D1, s5;\n\t"
		"madc.hi.cc.u32 s6, s13, 0x3D1, s6;\n\t"
		"madc.lo.cc.u32 s7, s15, 0x3D1, s7;\n\t"
		"madc.hi.u32    t8, s15, 0x3D1, t8;\n\t"
		"add.cc.u32     s1, s1, s8;\n\t"
		"addc.cc.u32    s2, s2, s9;\n\t"
		"addc.cc.u32    s3, s3, s10;\n\t"
		"addc.cc.u32    s4, s4, s11;\n\t"
		"addc.cc.u32    s5, s5, s12;\n\t"
		"addc.cc.u32    s6, s6, s13;\n\t"
		"addc.cc.u32    s7, s7, s14;\n\t"
		"addc.cc.u32    t8, t8, s15;\n\t"
		"addc.u32       t9, 0, 0;\n\t"
		"mad.lo.cc.u32  s0, t8, 0x3D1, s0;\n\t"
		"madc.hi.cc.u32 s1, t8, 0x3D1, s1;\n\t"
		"addc.u32       cA, t9, 0;\n\t"
		"mad.lo.u32     mid, t9, 0x3D1, t8;\n\t"
		"add.cc.u32     s1, s1, mid;\n\t"
		"addc.cc.u32    s2, s2, cA;\n\t"
		"addc.cc.u32    s3, s3, 0;\n\t"
		"addc.cc.u32    s4, s4, 0;\n\t"
		"addc.cc.u32    s5, s5, 0;\n\t"
		"addc.cc.u32    s6, s6, 0;\n\t"
		"addc.cc.u32    s7, s7, 0;\n\t"
		"addc.u32       cf, 0, 0;\n\t"
		"mul.lo.u32     c0, cf, 0x3D1;\n\t"
		"add.cc.u32     %0, s0, c0;\n\t"
		"addc.cc.u32    %1, s1, cf;\n\t"
		"addc.cc.u32    %2, s2, 0;\n\t"
		"addc.cc.u32    %3, s3, 0;\n\t"
		"addc.cc.u32    %4, s4, 0;\n\t"
		"addc.cc.u32    %5, s5, 0;\n\t"
		"addc.cc.u32    %6, s6, 0;\n\t"
		"addc.u32       %7, s7, 0;\n\t"
		"}\n\t"
		: "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3),
		  "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		  "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
}

// Optimal full-symmetry branchless 45-IMAD SqrAddModP_PTX: r = (a^2 + ad[0..8]) mod P in [0, 2^256-1].
// Uses 28 off-diagonal products + double + add ad[0..8] + 8 diagonals + 9-IMAD reduction + branchless carry fold.
__device__ __forceinline__ void SqrAddModP_PTX(u32 r[8], const u32 a[8], const u32 ad[9])
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7;
	asm(
		"{\n\t"
		".reg .u32 e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, pe1, pe2;\n\t"
		".reg .u32 o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15;\n\t"
		".reg .u32 po1, po2, po3, t8, t9, mid, cA, cf, c0;\n\t"
		// Phase 1A: 12 even-sum off-diagonal products
		"mul.lo.u32     e2,  %8,  %10;\n\t" "mul.hi.u32     e3,  %8,  %10;\n\t"
		"mul.lo.u32     e4,  %8,  %12;\n\t" "mul.hi.u32     e5,  %8,  %12;\n\t"
		"mul.lo.u32     e6,  %8,  %14;\n\t" "mul.hi.u32     e7,  %8,  %14;\n\t"
		"mul.lo.u32     e8,  %9,  %15;\n\t" "mul.hi.u32     e9,  %9,  %15;\n\t"
		"mul.lo.u32     e10, %11, %15;\n\t" "mul.hi.u32     e11, %11, %15;\n\t"
		"mul.lo.u32     e12, %13, %15;\n\t" "mul.hi.u32     e13, %13, %15;\n\t"

		"mad.lo.cc.u32  e4,  %9,  %11, e4;\n\t"  "madc.hi.cc.u32 e5,  %9,  %11, e5;\n\t"
		"madc.lo.cc.u32 e6,  %9,  %13, e6;\n\t"  "madc.hi.cc.u32 e7,  %9,  %13, e7;\n\t"
		"madc.lo.cc.u32 e8,  %10, %14, e8;\n\t"  "madc.hi.cc.u32 e9,  %10, %14, e9;\n\t"
		"madc.lo.cc.u32 e10, %12, %14, e10;\n\t" "madc.hi.cc.u32 e11, %12, %14, e11;\n\t"
		"addc.u32       pe1, 0, 0;\n\t"

		"mad.lo.cc.u32  e6,  %10, %12, e6;\n\t"  "madc.hi.cc.u32 e7,  %10, %12, e7;\n\t"
		"madc.lo.cc.u32 e8,  %11, %13, e8;\n\t"  "madc.hi.cc.u32 e9,  %11, %13, e9;\n\t"
		"addc.u32       pe2, 0, 0;\n\t"

		"add.cc.u32     e10, e10, pe2;\n\t"
		"addc.cc.u32    e11, e11, 0;\n\t"
		"addc.cc.u32    e12, e12, pe1;\n\t"
		"addc.u32       e13, e13, 0;\n\t"

		// Phase 1B: 16 odd-sum off-diagonal products
		"mul.lo.u32     o1,  %8,  %9;\n\t"  "mul.hi.u32     o2,  %8,  %9;\n\t"
		"mul.lo.u32     o3,  %8,  %11;\n\t" "mul.hi.u32     o4,  %8,  %11;\n\t"
		"mul.lo.u32     o5,  %8,  %13;\n\t" "mul.hi.u32     o6,  %8,  %13;\n\t"
		"mul.lo.u32     o7,  %8,  %15;\n\t" "mul.hi.u32     o8,  %8,  %15;\n\t"
		"mul.lo.u32     o9,  %10, %15;\n\t" "mul.hi.u32     o10, %10, %15;\n\t"
		"mul.lo.u32     o11, %12, %15;\n\t" "mul.hi.u32     o12, %12, %15;\n\t"
		"mul.lo.u32     o13, %14, %15;\n\t" "mul.hi.u32     o14, %14, %15;\n\t"

		"mad.lo.cc.u32  o3,  %9,  %10, o3;\n\t"  "madc.hi.cc.u32 o4,  %9,  %10, o4;\n\t"
		"madc.lo.cc.u32 o5,  %9,  %12, o5;\n\t"  "madc.hi.cc.u32 o6,  %9,  %12, o6;\n\t"
		"madc.lo.cc.u32 o7,  %9,  %14, o7;\n\t"  "madc.hi.cc.u32 o8,  %9,  %14, o8;\n\t"
		"madc.lo.cc.u32 o9,  %11, %14, o9;\n\t"  "madc.hi.cc.u32 o10, %11, %14, o10;\n\t"
		"madc.lo.cc.u32 o11, %13, %14, o11;\n\t" "madc.hi.cc.u32 o12, %13, %14, o12;\n\t"
		"addc.u32       po1, 0, 0;\n\t"

		"mad.lo.cc.u32  o5,  %10, %11, o5;\n\t"  "madc.hi.cc.u32 o6,  %10, %11, o6;\n\t"
		"madc.lo.cc.u32 o7,  %10, %13, o7;\n\t"  "madc.hi.cc.u32 o8,  %10, %13, o8;\n\t"
		"madc.lo.cc.u32 o9,  %12, %13, o9;\n\t"  "madc.hi.cc.u32 o10, %12, %13, o10;\n\t"
		"addc.u32       po2, 0, 0;\n\t"

		"mad.lo.cc.u32  o7,  %11, %12, o7;\n\t"  "madc.hi.cc.u32 o8,  %11, %12, o8;\n\t"
		"addc.u32       po3, 0, 0;\n\t"

		"add.cc.u32     o9,  o9,  po3;\n\t"
		"addc.cc.u32    o10, o10, 0;\n\t"
		"addc.cc.u32    o11, o11, po2;\n\t"
		"addc.cc.u32    o12, o12, 0;\n\t"
		"addc.cc.u32    o13, o13, po1;\n\t"
		"addc.u32       o14, o14, 0;\n\t"

		// Phase 1C: Merge even + odd off-diagonals
		"add.cc.u32     o2,  o2,  e2;\n\t"
		"addc.cc.u32    o3,  o3,  e3;\n\t"
		"addc.cc.u32    o4,  o4,  e4;\n\t"
		"addc.cc.u32    o5,  o5,  e5;\n\t"
		"addc.cc.u32    o6,  o6,  e6;\n\t"
		"addc.cc.u32    o7,  o7,  e7;\n\t"
		"addc.cc.u32    o8,  o8,  e8;\n\t"
		"addc.cc.u32    o9,  o9,  e9;\n\t"
		"addc.cc.u32    o10, o10, e10;\n\t"
		"addc.cc.u32    o11, o11, e11;\n\t"
		"addc.cc.u32    o12, o12, e12;\n\t"
		"addc.cc.u32    o13, o13, e13;\n\t"
		"addc.u32       o14, o14, 0;\n\t"

		// Phase 2A: Double off-diagonals and add ad[1..8]
		"add.cc.u32     o1,  o1,  o1;\n\t"
		"addc.cc.u32    o2,  o2,  o2;\n\t"
		"addc.cc.u32    o3,  o3,  o3;\n\t"
		"addc.cc.u32    o4,  o4,  o4;\n\t"
		"addc.cc.u32    o5,  o5,  o5;\n\t"
		"addc.cc.u32    o6,  o6,  o6;\n\t"
		"addc.cc.u32    o7,  o7,  o7;\n\t"
		"addc.cc.u32    o8,  o8,  o8;\n\t"
		"addc.cc.u32    o9,  o9,  o9;\n\t"
		"addc.cc.u32    o10, o10, o10;\n\t"
		"addc.cc.u32    o11, o11, o11;\n\t"
		"addc.cc.u32    o12, o12, o12;\n\t"
		"addc.cc.u32    o13, o13, o13;\n\t"
		"addc.cc.u32    o14, o14, o14;\n\t"
		"addc.u32       o15, 0,   0;\n\t"

		"add.cc.u32     o1,  o1,  %17;\n\t"
		"addc.cc.u32    o2,  o2,  %18;\n\t"
		"addc.cc.u32    o3,  o3,  %19;\n\t"
		"addc.cc.u32    o4,  o4,  %20;\n\t"
		"addc.cc.u32    o5,  o5,  %21;\n\t"
		"addc.cc.u32    o6,  o6,  %22;\n\t"
		"addc.cc.u32    o7,  o7,  %23;\n\t"
		"addc.cc.u32    o8,  o8,  %24;\n\t"
		"addc.cc.u32    o9,  o9,  0;\n\t"
		"addc.cc.u32    o10, o10, 0;\n\t"
		"addc.cc.u32    o11, o11, 0;\n\t"
		"addc.cc.u32    o12, o12, 0;\n\t"
		"addc.cc.u32    o13, o13, 0;\n\t"
		"addc.cc.u32    o14, o14, 0;\n\t"
		"addc.u32       o15, o15, 0;\n\t"

		// Phase 2B: Add 8 diagonal squares a[i]*a[i]
		"mad.lo.cc.u32  o0,  %8,  %8,  %16;\n\t" "madc.hi.cc.u32 o1,  %8,  %8,  o1;\n\t"
		"madc.lo.cc.u32 o2,  %9,  %9,  o2;\n\t"  "madc.hi.cc.u32 o3,  %9,  %9,  o3;\n\t"
		"madc.lo.cc.u32 o4,  %10, %10, o4;\n\t"  "madc.hi.cc.u32 o5,  %10, %10, o5;\n\t"
		"madc.lo.cc.u32 o6,  %11, %11, o6;\n\t"  "madc.hi.cc.u32 o7,  %11, %11, o7;\n\t"
		"madc.lo.cc.u32 o8,  %12, %12, o8;\n\t"  "madc.hi.cc.u32 o9,  %12, %12, o9;\n\t"
		"madc.lo.cc.u32 o10, %13, %13, o10;\n\t" "madc.hi.cc.u32 o11, %13, %13, o11;\n\t"
		"madc.lo.cc.u32 o12, %14, %14, o12;\n\t" "madc.hi.cc.u32 o13, %14, %14, o13;\n\t"
		"madc.lo.cc.u32 o14, %15, %15, o14;\n\t" "madc.hi.u32    o15, %15, %15, o15;\n\t"

		// Phase 3: Secp256k1 9-IMAD reduction + branchless final carry fold
		"mad.lo.cc.u32  o0, o8,  0x3D1, o0;\n\t"
		"madc.hi.cc.u32 o1, o8,  0x3D1, o1;\n\t"
		"madc.lo.cc.u32 o2, o10, 0x3D1, o2;\n\t"
		"madc.hi.cc.u32 o3, o10, 0x3D1, o3;\n\t"
		"madc.lo.cc.u32 o4, o12, 0x3D1, o4;\n\t"
		"madc.hi.cc.u32 o5, o12, 0x3D1, o5;\n\t"
		"madc.lo.cc.u32 o6, o14, 0x3D1, o6;\n\t"
		"madc.hi.cc.u32 o7, o14, 0x3D1, o7;\n\t"
		"addc.u32       t8, 0, 0;\n\t"
		"mad.lo.cc.u32  o1, o9,  0x3D1, o1;\n\t"
		"madc.hi.cc.u32 o2, o9,  0x3D1, o2;\n\t"
		"madc.lo.cc.u32 o3, o11, 0x3D1, o3;\n\t"
		"madc.hi.cc.u32 o4, o11, 0x3D1, o4;\n\t"
		"madc.lo.cc.u32 o5, o13, 0x3D1, o5;\n\t"
		"madc.hi.cc.u32 o6, o13, 0x3D1, o6;\n\t"
		"madc.lo.cc.u32 o7, o15, 0x3D1, o7;\n\t"
		"madc.hi.u32    t8, o15, 0x3D1, t8;\n\t"
		"add.cc.u32     o1, o1, o8;\n\t"
		"addc.cc.u32    o2, o2, o9;\n\t"
		"addc.cc.u32    o3, o3, o10;\n\t"
		"addc.cc.u32    o4, o4, o11;\n\t"
		"addc.cc.u32    o5, o5, o12;\n\t"
		"addc.cc.u32    o6, o6, o13;\n\t"
		"addc.cc.u32    o7, o7, o14;\n\t"
		"addc.cc.u32    t8, t8, o15;\n\t"
		"addc.u32       t9, 0, 0;\n\t"
		"mad.lo.cc.u32  o0, t8, 0x3D1, o0;\n\t"
		"madc.hi.cc.u32 o1, t8, 0x3D1, o1;\n\t"
		"addc.u32       cA, t9, 0;\n\t"
		"mad.lo.u32     mid, t9, 0x3D1, t8;\n\t"
		"add.cc.u32     o1, o1, mid;\n\t"
		"addc.cc.u32    o2, o2, cA;\n\t"
		"addc.cc.u32    o3, o3, 0;\n\t"
		"addc.cc.u32    o4, o4, 0;\n\t"
		"addc.cc.u32    o5, o5, 0;\n\t"
		"addc.cc.u32    o6, o6, 0;\n\t"
		"addc.cc.u32    o7, o7, 0;\n\t"
		"addc.u32       cf, 0, 0;\n\t"
		"mul.lo.u32     c0, cf, 0x3D1;\n\t"
		"add.cc.u32     %0, o0, c0;\n\t"
		"addc.cc.u32    %1, o1, cf;\n\t"
		"addc.cc.u32    %2, o2, 0;\n\t"
		"addc.cc.u32    %3, o3, 0;\n\t"
		"addc.cc.u32    %4, o4, 0;\n\t"
		"addc.cc.u32    %5, o5, 0;\n\t"
		"addc.cc.u32    %6, o6, 0;\n\t"
		"addc.u32       %7, o7, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
		  "r"(ad[0]), "r"(ad[1]), "r"(ad[2]), "r"(ad[3]),
		  "r"(ad[4]), "r"(ad[5]), "r"(ad[6]), "r"(ad[7]), "r"(ad[8])
	);
	r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
	r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;
}

// Optimal full-symmetry 45-IMAD SqrModP_PTX: r = a^2 mod P.
__device__ __forceinline__ void SqrModP_PTX(u32 r[8], const u32 a[8])
{
	const u32 zero9[9] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
	SqrAddModP_PTX(r, a, zero9);
}

// Single-block PTX 288-bit helpers for InvModP_PTX_Inline (all use internal s0..s8 -> zero aliasing risk)
__device__ __forceinline__ void add_288_ptx(u32 res[9], const u32 a[9], const u32 b[9])
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7, r8;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, s8;\n\t"
		"add.cc.u32  s0, %9,  %18;\n\t"
		"addc.cc.u32 s1, %10, %19;\n\t"
		"addc.cc.u32 s2, %11, %20;\n\t"
		"addc.cc.u32 s3, %12, %21;\n\t"
		"addc.cc.u32 s4, %13, %22;\n\t"
		"addc.cc.u32 s5, %14, %23;\n\t"
		"addc.cc.u32 s6, %15, %24;\n\t"
		"addc.cc.u32 s7, %16, %25;\n\t"
		"addc.u32    s8, %17, %26;\n\t"
		"mov.u32 %0, s0; mov.u32 %1, s1; mov.u32 %2, s2; mov.u32 %3, s3;\n\t"
		"mov.u32 %4, s4; mov.u32 %5, s5; mov.u32 %6, s6; mov.u32 %7, s7; mov.u32 %8, s8;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(r8)
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
		  "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(a[8]),
		  "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		  "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]), "r"(b[8])
	);
	res[0] = r0; res[1] = r1; res[2] = r2; res[3] = r3;
	res[4] = r4; res[5] = r5; res[6] = r6; res[7] = r7; res[8] = r8;
}

__device__ __forceinline__ void neg_288_ptx(u32 res[9])
{
	asm(
		"sub.cc.u32  %0, 0, %0;\n\t"
		"subc.cc.u32 %1, 0, %1;\n\t"
		"subc.cc.u32 %2, 0, %2;\n\t"
		"subc.cc.u32 %3, 0, %3;\n\t"
		"subc.cc.u32 %4, 0, %4;\n\t"
		"subc.cc.u32 %5, 0, %5;\n\t"
		"subc.cc.u32 %6, 0, %6;\n\t"
		"subc.cc.u32 %7, 0, %7;\n\t"
		"subc.u32    %8, 0, %8;\n\t"
		: "+r"(res[0]), "+r"(res[1]), "+r"(res[2]), "+r"(res[3]),
		  "+r"(res[4]), "+r"(res[5]), "+r"(res[6]), "+r"(res[7]), "+r"(res[8])
	);
}

__device__ __forceinline__ void mul_288_by_i32_ptx(u32 res[9], const u32 v[9], int ival32)
{
	u32 m = (u32)(ival32 < 0 ? -ival32 : ival32);
	u32 r0, r1, r2, r3, r4, r5, r6, r7, r8;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, s8;\n\t"
		"mul.lo.u32     s0, %9,  %18;\n\t" "mul.hi.u32     s1, %9,  %18;\n\t"
		"mul.lo.u32     s2, %11, %18;\n\t" "mul.hi.u32     s3, %11, %18;\n\t"
		"mul.lo.u32     s4, %13, %18;\n\t" "mul.hi.u32     s5, %13, %18;\n\t"
		"mul.lo.u32     s6, %15, %18;\n\t" "mul.hi.u32     s7, %15, %18;\n\t"
		"mad.lo.cc.u32  s1, %10, %18, s1;\n\t"
		"madc.hi.cc.u32 s2, %10, %18, s2;\n\t"
		"madc.lo.cc.u32 s3, %12, %18, s3;\n\t"
		"madc.hi.cc.u32 s4, %12, %18, s4;\n\t"
		"madc.lo.cc.u32 s5, %14, %18, s5;\n\t"
		"madc.hi.cc.u32 s6, %14, %18, s6;\n\t"
		"madc.lo.cc.u32 s7, %16, %18, s7;\n\t"
		"madc.hi.u32    s8, %16, %18, 0;\n\t"
		"mad.lo.u32     s8, %17, %18, s8;\n\t"
		"mov.u32 %0, s0; mov.u32 %1, s1; mov.u32 %2, s2; mov.u32 %3, s3;\n\t"
		"mov.u32 %4, s4; mov.u32 %5, s5; mov.u32 %6, s6; mov.u32 %7, s7; mov.u32 %8, s8;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(r8)
		: "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
		  "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]),
		  "r"(m)
	);
	res[0] = r0; res[1] = r1; res[2] = r2; res[3] = r3;
	res[4] = r4; res[5] = r5; res[6] = r6; res[7] = r7; res[8] = r8;
	if (ival32 < 0)
		neg_288_ptx(res);
}

__device__ __forceinline__ void mul_P_by_32_ptx(u32 res[9], u32 val)
{
	u32 r0, r1, r2, r3, r4, r5, r6, r7, r8;
	asm(
		"{\n\t"
		".reg .u32 s0, s1, s2, s3, s4, s5, s6, s7, s8, t0, t1, t2;\n\t"
		"mul.lo.u32  t0, %9, 0x3D1;\n\t"
		"mul.hi.u32  t1, %9, 0x3D1;\n\t"
		"add.cc.u32  t1, t1, %9;\n\t"
		"addc.u32    t2, 0, 0;\n\t"
		"sub.cc.u32  s0, 0, t0;\n\t"
		"subc.cc.u32 s1, 0, t1;\n\t"
		"subc.cc.u32 s2, 0, t2;\n\t"
		"subc.cc.u32 s3, 0, 0;\n\t"
		"subc.cc.u32 s4, 0, 0;\n\t"
		"subc.cc.u32 s5, 0, 0;\n\t"
		"subc.cc.u32 s6, 0, 0;\n\t"
		"subc.cc.u32 s7, 0, 0;\n\t"
		"subc.u32    s8, %9, 0;\n\t"
		"mov.u32 %0, s0; mov.u32 %1, s1; mov.u32 %2, s2; mov.u32 %3, s3;\n\t"
		"mov.u32 %4, s4; mov.u32 %5, s5; mov.u32 %6, s6; mov.u32 %7, s7; mov.u32 %8, s8;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(r8)
		: "r"(val)
	);
	res[0] = r0; res[1] = r1; res[2] = r2; res[3] = r3;
	res[4] = r4; res[5] = r5; res[6] = r6; res[7] = r7; res[8] = r8;
}

__device__ __forceinline__ void add_288_P_ptx(u32 res[9])
{
	asm(
		"add.cc.u32  %0, %0, 0xFFFFFC2F;\n\t"
		"addc.cc.u32 %1, %1, 0xFFFFFFFE;\n\t"
		"addc.cc.u32 %2, %2, 0xFFFFFFFF;\n\t"
		"addc.cc.u32 %3, %3, 0xFFFFFFFF;\n\t"
		"addc.cc.u32 %4, %4, 0xFFFFFFFF;\n\t"
		"addc.cc.u32 %5, %5, 0xFFFFFFFF;\n\t"
		"addc.cc.u32 %6, %6, 0xFFFFFFFF;\n\t"
		"addc.cc.u32 %7, %7, 0xFFFFFFFF;\n\t"
		"addc.u32    %8, %8, 0;\n\t"
		: "+r"(res[0]), "+r"(res[1]), "+r"(res[2]), "+r"(res[3]),
		  "+r"(res[4]), "+r"(res[5]), "+r"(res[6]), "+r"(res[7]), "+r"(res[8])
	);
}

__device__ __forceinline__ void sub_288_P_ptx(u32 res[9])
{
	asm(
		"sub.cc.u32  %0, %0, 0xFFFFFC2F;\n\t"
		"subc.cc.u32 %1, %1, 0xFFFFFFFE;\n\t"
		"subc.cc.u32 %2, %2, 0xFFFFFFFF;\n\t"
		"subc.cc.u32 %3, %3, 0xFFFFFFFF;\n\t"
		"subc.cc.u32 %4, %4, 0xFFFFFFFF;\n\t"
		"subc.cc.u32 %5, %5, 0xFFFFFFFF;\n\t"
		"subc.cc.u32 %6, %6, 0xFFFFFFFF;\n\t"
		"subc.cc.u32 %7, %7, 0xFFFFFFFF;\n\t"
		"subc.u32    %8, %8, 0;\n\t"
		: "+r"(res[0]), "+r"(res[1]), "+r"(res[2]), "+r"(res[3]),
		  "+r"(res[4]), "+r"(res[5]), "+r"(res[6]), "+r"(res[7]), "+r"(res[8])
	);
}

// Fast single-block PTX 30-bit Bernstein-Yang divstep modular inversion mod P.
// res must have 9 u32 elements; returns canonical res[0..7] in [0, P-1] with res[8] = 0.
__device__ __forceinline__ void InvModP_PTX_Inline(u32 res[9])
{
	int matrix[4], _val, _modp, index, cnt, mx, kbnt;
	u32 modp[9];
	u32 val[9];
	u32 a[9];
	u32 tmp0[9], tmp1[9], tmp2[9], tmp3[9];

	modp[0] = 0xFFFFFC2Fu; modp[1] = 0xFFFFFFFEu;
	modp[2] = 0xFFFFFFFFu; modp[3] = 0xFFFFFFFFu;
	modp[4] = 0xFFFFFFFFu; modp[5] = 0xFFFFFFFFu;
	modp[6] = 0xFFFFFFFFu; modp[7] = 0xFFFFFFFFu;
	modp[8] = 0u;
	res[8] = 0u;
	val[0] = res[0]; val[1] = res[1]; val[2] = res[2]; val[3] = res[3];
	val[4] = res[4]; val[5] = res[5]; val[6] = res[6]; val[7] = res[7];
	val[8] = 0u;

	if ((val[0] | val[1] | val[2] | val[3] | val[4] | val[5] | val[6] | val[7]) == 0u)
		return;

	matrix[0] = matrix[3] = 1;
	matrix[1] = matrix[2] = 0;
	kbnt = -1;
	_val = (int)res[0];
	_modp = (int)0xFFFFFC2Fu;
	index = __ffs(_val | 0x40000000) - 1;
	APPLY_DIV_SHIFT();
	cnt = 30 - index;
	while (cnt > 0)
	{
		if (kbnt < 0)
			DO_INV_STEP();
		mx = (kbnt + 1 < cnt) ? 31 - kbnt : 32 - cnt;
		i32 mul = (-_modp * _val) & 7;
		mul &= (int)(0xFFFFFFFFu >> mx);
		_val += _modp * mul;
		matrix[2] += matrix[0] * mul;
		matrix[3] += matrix[1] * mul;
		index = __ffs(_val | (1 << cnt)) - 1;
		APPLY_DIV_SHIFT();
		cnt -= index;
	}
	mul_288_by_i32_ptx(tmp0, modp, matrix[0]);
	mul_288_by_i32_ptx(tmp1, val, matrix[1]);
	mul_288_by_i32_ptx(tmp2, modp, matrix[2]);
	mul_288_by_i32_ptx(tmp3, val, matrix[3]);
	add_288_ptx(modp, tmp0, tmp1);
	shiftR_288_by_30(modp);
	add_288_ptx(val, tmp2, tmp3);
	shiftR_288_by_30(val);
	set_288_i32(tmp1, matrix[1]);
	set_288_i32(tmp3, matrix[3]);
	mul_P_by_32_ptx(res, (tmp1[0] * 0xD2253531u) & 0x3FFFFFFFu);
	add_288_ptx(res, res, tmp1);
	shiftR_288_by_30(res);
	mul_P_by_32_ptx(a, (tmp3[0] * 0xD2253531u) & 0x3FFFFFFFu);
	add_288_ptx(a, a, tmp3);
	shiftR_288_by_30(a);

	while (1)
	{
		matrix[0] = matrix[3] = 1;
		matrix[1] = matrix[2] = 0;
		_val = (int)val[0];
		_modp = (int)modp[0];
		index = __ffs(_val | 0x40000000) - 1;
		APPLY_DIV_SHIFT();
		cnt = 30 - index;
		while (cnt > 0)
		{
			if (kbnt < 0)
				DO_INV_STEP();
			mx = (kbnt + 1 < cnt) ? 31 - kbnt : 32 - cnt;
			i32 mul = (-_modp * _val) & 7;
			mul &= (int)(0xFFFFFFFFu >> mx);
			_val += _modp * mul;
			matrix[2] += matrix[0] * mul;
			matrix[3] += matrix[1] * mul;
			index = __ffs(_val | (1 << cnt)) - 1;
			APPLY_DIV_SHIFT();
			cnt -= index;
		}
		mul_288_by_i32_ptx(tmp0, modp, matrix[0]);
		mul_288_by_i32_ptx(tmp1, val, matrix[1]);
		mul_288_by_i32_ptx(tmp2, modp, matrix[2]);
		mul_288_by_i32_ptx(tmp3, val, matrix[3]);
		add_288_ptx(modp, tmp0, tmp1);
		shiftR_288_by_30(modp);
		add_288_ptx(val, tmp2, tmp3);
		shiftR_288_by_30(val);
		mul_288_by_i32_ptx(tmp0, res, matrix[0]);
		mul_288_by_i32_ptx(tmp1, a, matrix[1]);

		if ((val[0] | val[1] | val[2] | val[3] | val[4] | val[5] | val[6] | val[7]) == 0u)
			break;

		mul_288_by_i32_ptx(tmp2, res, matrix[2]);
		mul_288_by_i32_ptx(tmp3, a, matrix[3]);
		mul_P_by_32_ptx(res, ((tmp0[0] + tmp1[0]) * 0xD2253531u) & 0x3FFFFFFFu);
		add_288_ptx(res, res, tmp0);
		add_288_ptx(res, res, tmp1);
		shiftR_288_by_30(res);
		mul_P_by_32_ptx(a, ((tmp2[0] + tmp3[0]) * 0xD2253531u) & 0x3FFFFFFFu);
		add_288_ptx(a, a, tmp2);
		add_288_ptx(a, a, tmp3);
		shiftR_288_by_30(a);
	}
	mul_P_by_32_ptx(res, ((tmp0[0] + tmp1[0]) * 0xD2253531u) & 0x3FFFFFFFu);
	add_288_ptx(res, res, tmp0);
	add_288_ptx(res, res, tmp1);
	shiftR_288_by_30(res);
	if ((int)modp[8] < 0)
		neg_288_ptx(res);
	while ((int)res[8] < 0)
		add_288_P_ptx(res);
	while ((int)res[8] > 0)
		sub_288_P_ptx(res);
	CanonP_PTX(res);
}



