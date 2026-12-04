/*
 * hls_stream_mock.h - Mock hls::stream for standalone compilation
 * This allows the HLS code to be compiled and tested with standard C++
 */

#ifndef HLS_STREAM_MOCK_H
#define HLS_STREAM_MOCK_H

#include <queue>
#include <cstddef>

namespace hls {

template <typename T>
class stream {
private:
    std::queue<T> data_;
    
public:
    stream() = default;
    
    void write(const T& val) {
        data_.push(val);
    }
    
    T read() {
        if (data_.empty()) {
            // Return zero instead of blocking
            T zero;
            zero = 0;
            return zero;
        }
        T val = data_.front();
        data_.pop();
        return val;
    }
    
    bool empty() const {
        return data_.empty();
    }
    
    size_t size() const {
        return data_.size();
    }
    
    void clear() {
        while (!data_.empty()) data_.pop();
    }
};

} // namespace hls

// Mock ap_fixed and ap_int types for standalone compilation
// In real HLS, these are from Vivado HLS libraries

#ifndef __SYNTHESIS__
// Simple fixed-point mock using float
template <int W, int I>
class ap_fixed {
    float val_;
public:
    ap_fixed() : val_(0) {}
    ap_fixed(float v) : val_(v) {}
    ap_fixed(double v) : val_((float)v) {}
    ap_fixed(int v) : val_((float)v) {}
    ap_fixed(long v) : val_((float)v) {}
    ap_fixed(long long v) : val_((float)v) {}
    
    operator float() const { return val_; }
    operator double() const { return val_; }
    operator int() const { return (int)val_; }
    
    ap_fixed& operator=(float v) { val_ = v; return *this; }
    ap_fixed& operator=(double v) { val_ = (float)v; return *this; }
    ap_fixed& operator=(int v) { val_ = (float)v; return *this; }
    ap_fixed& operator=(long v) { val_ = (float)v; return *this; }
    ap_fixed& operator=(long long v) { val_ = (float)v; return *this; }
    
    ap_fixed operator+(const ap_fixed& other) const { return ap_fixed(val_ + other.val_); }
    ap_fixed operator-(const ap_fixed& other) const { return ap_fixed(val_ - other.val_); }
    ap_fixed operator*(const ap_fixed& other) const { return ap_fixed(val_ * other.val_); }
    ap_fixed operator/(const ap_fixed& other) const { return ap_fixed(val_ / other.val_); }
    
    bool operator>(const ap_fixed& other) const { return val_ > other.val_; }
    bool operator<(const ap_fixed& other) const { return val_ < other.val_; }
    bool operator>=(const ap_fixed& other) const { return val_ >= other.val_; }
    bool operator<=(const ap_fixed& other) const { return val_ <= other.val_; }
    bool operator==(const ap_fixed& other) const { return val_ == other.val_; }
};

template <int W>
class ap_int {
    int val_;
public:
    ap_int() : val_(0) {}
    ap_int(int v) : val_(v) {}
    
    operator int() const { return val_; }
    ap_int& operator=(int v) { val_ = v; return *this; }
};

template <int W>
class ap_uint {
    unsigned int val_;
public:
    ap_uint() : val_(0) {}
    ap_uint(unsigned int v) : val_(v) {}
    
    operator unsigned int() const { return val_; }
    ap_uint& operator=(unsigned int v) { val_ = v; return *this; }
};

#define AP_INT_MAX_W 1024
#endif

#endif // HLS_STREAM_MOCK_H
