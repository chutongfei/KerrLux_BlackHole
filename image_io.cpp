#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputFile.h>
#include <OpenEXR/ImfOutputFile.h>
#include <png.h>
#include <jpeglib.h>
#include <csetjmp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace exr=OPENEXR_IMF_NAMESPACE;
extern "C" void *sky_read(const char *path,int *width,int *height) try {
    exr::InputFile file(path,4);
    const auto &box=file.header().dataWindow(); int w=box.max.x-box.min.x+1,h=box.max.y-box.min.y+1;
    if(w<2 || h<2 || w>65536 || h>32768) throw std::runtime_error("unsupported EXR sky window");
    std::unique_ptr<uint16_t[]> data(new uint16_t[size_t(w)*h*4]);
    exr::FrameBuffer frame; int c=0;
    for(const char *name:{"R","G","B"}) {
        if(!file.header().channels().findChannel(name)) throw std::runtime_error("sky needs RGB channels");
        frame.insert(name,exr::Slice::Make(exr::HALF,data.get()+c++,box,8,size_t(w)*8));
    }
    file.setFrameBuffer(frame); file.readPixels(box.min.y,box.max.y); *width=w; *height=h; return data.release();
} catch(const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return nullptr; }
extern "C" void sky_free(void *data) { delete[] static_cast<uint16_t*>(data); }
extern "C" int save_exr(const char *path,float *image,int w,int h) try {
    exr::Header header(w,h); header.compression()=exr::NO_COMPRESSION; exr::FrameBuffer frame; int c=0;
    for(const char *name:{"R","G","B"}) {
        header.channels().insert(name,exr::Channel(exr::FLOAT));
        frame.insert(name,exr::Slice(exr::FLOAT,reinterpret_cast<char*>(image+c++),12,size_t(w)*12));
    }
    exr::OutputFile file(path,header,4); file.setFrameBuffer(frame); file.writePixels(h); return 0;
} catch(const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
static float aces(float x) { return (x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f); }
static void agx(float (&v)[3]) {
    constexpr float inM[][3]={{.84247906f,.07843360f,.07922375f},{.04232824f,.87846864f,.07916613f},{.04237565f,.07843360f,.87914297f}};
    constexpr float outM[][3]={{1.1968790f,-.09802088f,-.09902974f},{-.05289685f,1.1519031f,-.09896118f},{-.05297164f,-.09804345f,1.1510737f}};
    float q[3]{};
    for(int j=0;j<3;++j) {
        float x=std::clamp((log2f(std::max(inM[j][0]*v[0]+inM[j][1]*v[1]+inM[j][2]*v[2],1e-10f))+12.47393f)/16.5f,0.f,1.f);
        q[j]=((((((15.5f*x-40.14f)*x+31.96f)*x-6.868f)*x+.4298f)*x+.1191f)*x-.00232f);
    }
    for(int j=0;j<3;++j) v[j]=std::max(0.f,outM[j][0]*q[0]+outM[j][1]*q[1]+outM[j][2]*q[2]);
}
struct JpegError { jpeg_error_mgr manager; std::jmp_buf failure; };
static void jpeg_failure(j_common_ptr info) {
    auto *err=reinterpret_cast<JpegError*>(info->err); (*info->err->output_message)(info); std::longjmp(err->failure,1);
}
static int save_jpg(const char *path,const unsigned char *rgb,int w,int h) {
    FILE *file=fopen(path,"wb"); if(!file) { perror(path); return -1; }
    jpeg_compress_struct enc{}; JpegError log{}; enc.err=jpeg_std_error(&log.manager); log.manager.error_exit=jpeg_failure;
    if(setjmp(log.failure)) { jpeg_destroy_compress(&enc); fclose(file); return -1; }
    jpeg_create_compress(&enc); jpeg_stdio_dest(&enc,file);
    enc.image_width=w; enc.image_height=h; enc.input_components=3; enc.in_color_space=JCS_RGB; jpeg_set_defaults(&enc);
    for(auto *ch=enc.comp_info;ch!=enc.comp_info+3;++ch) ch->h_samp_factor=ch->v_samp_factor=1;
    jpeg_set_quality(&enc,97,TRUE); jpeg_start_compress(&enc,TRUE);
    while(enc.next_scanline<enc.image_height) {
        auto *row=const_cast<unsigned char*>(rgb+size_t(enc.next_scanline)*w*3); jpeg_write_scanlines(&enc,&row,1);
    }
    jpeg_finish_compress(&enc); jpeg_destroy_compress(&enc); return fclose(file)==0?0:-1;
}
struct DisplayReport { double percentile,gain,whiteFraction; };
extern "C" int save_display(const char *path,const char *jpg,const float *image,int w,int h,int tone,
                           double ev,int automatic,double percentile,double softness,
                           double white,double whiten,double toePower,double chromaGamma,
                           double highlightWhiten,DisplayReport *report) {
    const size_t area=size_t(w)*h; std::vector<float> pop,fallback; pop.reserve(area/4);
    for(size_t p=0;p<3*area;p+=3) {
        const float *px=image+p; if(!std::all_of(px,px+3,[](float x) { return std::isfinite(x); })) return -1;
        float pk=*std::max_element(px,px+3);
        if(pk>(tone==4?.45f:0.f)) pop.push_back(pk); else if(tone==4 && pk>1e-4f) fallback.push_back(pk);
    }
    if(tone==4 && pop.size()<area/500) pop.swap(fallback);
    std::vector<float>().swap(fallback); double anchor=0;
    if(!pop.empty()) {
        size_t lvl=size_t((pop.size()-1)*percentile/100);
        std::nth_element(pop.begin(),pop.begin()+lvl,pop.end()); anchor=pop[lvl];
    }
    double gain=exp2(ev)*(automatic && anchor>0?(tone==4?4.6:white*.25)/anchor:1);
    std::vector<float>().swap(pop);
    FILE *file=fopen(path,"wb"); if(!file) { perror(path); return -1; }
    std::vector<unsigned char> row(size_t(w)*6),bytes(area*3);
    png_structp png=png_create_write_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    png_infop info=png?png_create_info_struct(png):nullptr;
    if(!png || !info || setjmp(png_jmpbuf(png))) { if(png) png_destroy_write_struct(&png,info?&info:nullptr); fclose(file); return -1; }
    png_init_io(png,file);
    png_set_IHDR(png,info,w,h,16,PNG_COLOR_TYPE_RGB,PNG_INTERLACE_NONE,PNG_COMPRESSION_TYPE_DEFAULT,PNG_FILTER_TYPE_DEFAULT);
    png_set_sRGB(png,info,PNG_sRGB_INTENT_PERCEPTUAL); png_set_compression_level(png,3); png_write_info(png,info);
    const float s=float(softness),W=float(white),denom=asinhf(s*W); size_t sat=0,x=0;
    for(size_t p=0;p<3*area;p+=3) {
        float v[3]{float(std::max(0.,image[p]*gain)),float(std::max(0.,image[p+1]*gain)),float(std::max(0.,image[p+2]*gain))};
        float pk=std::max({v[0],v[1],v[2]});
        if(tone==4 && pk>1e-12f) {
            float pw=powf(pk,float(toePower)), mapped=pw/(1+pw);
            float blend=float(highlightWhiten)*std::clamp((pk-3.8f)/8.5f,0.f,1.f);
            float cg=1.f+float(chromaGamma-1.)*std::clamp((pk-.10f)/.22f,0.f,1.f);
            if(v[0]>4.5f*v[1]) cg=std::min(cg,1.06f);
            for(float &ch:v) ch=((1-blend)*powf(ch/pk,cg)+blend)*mapped;
        } else if(tone==0 && pk>0) {
            float mapped=std::min(1.f,asinhf(s*pk)/denom), blend=float(whiten)*std::clamp((pk-.45f*W)/(1.5f*W),0.f,1.f);
            for(float &ch:v) ch=ch*(mapped/pk)*(1-blend)+blend*mapped;
        } else if(tone==1 && pk>0) {
            float Y=.2126f*v[0]+.7152f*v[1]+.0722f*v[2], sc=std::min(1.f/pk,aces(Y)/Y);
            for(float &ch:v) ch*=sc;
        } else if(tone==2) agx(v);
        auto *pngPx=row.data()+6*x, *jpgPx=bytes.data()+p;
        for(float ch:v) {
            float z=std::clamp(ch,0.f,1.f); z=z<=.0031308f?12.92f*z:1.055f*powf(z,1.f/2.4f)-.055f;
            unsigned code=std::lround(z*65535); *pngPx++=code>>8; *pngPx++=code&255; *jpgPx++=std::lround(z*255);
        }
        sat+=*std::min_element(jpgPx-3,jpgPx)>250;
        if(++x==size_t(w)) { png_write_row(png,row.data()); x=0; }
    }
    png_write_end(png,info); png_destroy_write_struct(&png,&info);
    if(fclose(file)!=0) return -1;
    *report={anchor,gain,double(sat)/area}; return save_jpg(jpg,bytes.data(),w,h);
}
