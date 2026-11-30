#ifndef COREAI3D_COMMON_HPP
#define COREAI3D_COMMON_HPP

// Platform-specific includes and macros
#ifdef _WIN32
// Windows-specific macros to prevent WinSock.h conflicts and optimize windows.h
#ifndef _WINSOCKAPI_
#define _WINSOCKAPI_
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

// Standard C++ Library Includes
#include <thread>
#include <iterator>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <memory>
#include <functional>
#include <chrono>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include <regex>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <random>
#include <future>
#include <optional>
#include <filesystem>
#include <unordered_map>
#include <map>
#include <iomanip>

// External library headers
#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <boost/program_options.hpp>
#include <boost/asio.hpp>
#include <boost/beast.hpp>

// #ifdef USE_MYSQL
// #include <mysqlx/xdevapi.h>
// #endif

// Namespace aliases
namespace net = boost::asio;
namespace beast = boost::beast;
namespace po = boost::program_options;

// ---------------------------------------------------------------------------
// UTF-8 safety helpers for nlohmann::json
// ---------------------------------------------------------------------------
// MySQL Connector/C++ X DevAPI can return bytes that are not valid UTF-8 when
// the server charset is not utf8mb4.  nlohmann::json::dump() throws
// [json.exception.type_error.316] incomplete UTF-8 string when it encounters
// such bytes.  These helpers sanitize every string before it enters a json
// object, eliminating the crash at the source.

/// Replace every byte that cannot be decoded as UTF-8 with U+FFFD (replacement
/// character).  Control characters below 0x20 (except tab/CR/LF) are also
/// replaced to keep output safe for JSON and terminal display.
inline std::string to_valid_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        // ASCII printable + tab/CR/LF
        if (c == 0x09 || c == 0x0A || c == 0x0D || (c >= 0x20 && c <= 0x7E)) {
            out.push_back(static_cast<char>(c));
            continue;
        }
        // Start of a 2-byte sequence: 0xC2-0xDF followed by 0x80-0xBF
        if (c >= 0xC2 && c <= 0xDF && i + 1 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            if (c2 >= 0x80 && c2 <= 0xBF) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
                ++i;
                continue;
            }
        }
        // Start of a 3-byte sequence: 0xE0-0xEF followed by two 0x80-0xBF
        if (c >= 0xE0 && c <= 0xEF && i + 2 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 2]);
            if (c2 >= 0x80 && c2 <= 0xBF && c3 >= 0x80 && c3 <= 0xBF) {
                // Reject overlong encodings and surrogate halves
                if ((c == 0xE0 && c2 < 0xA0) ||
                    (c == 0xED && c2 >= 0xA0 && c2 <= 0xBF) ||
                    (c == 0xEF && c2 == 0xBF && (c3 & 0xFE) == 0xBE)) {
                    out.append("\xEF\xBF\xBD", 3);  // U+FFFD
                    i += 2;
                    continue;
                }
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                i += 2;
                continue;
            }
        }
        // Start of a 4-byte sequence: 0xF0-0xF7 followed by three 0x80-0xBF
        if (c >= 0xF0 && c <= 0xF7 && i + 3 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c4 = static_cast<unsigned char>(s[i + 3]);
            if (c2 >= 0x80 && c2 <= 0xBF && c3 >= 0x80 && c3 <= 0xBF && c4 >= 0x80 && c4 <= 0xBF) {
                // Reject values > U+10FFFF
                if (c == 0xF0 && c2 < 0x90) {
                    out.append("\xEF\xBF\xBD", 3);
                    i += 3;
                    continue;
                }
                if (c == 0xF4 && c2 > 0x8F) {
                    out.append("\xEF\xBF\xBD", 3);
                    i += 3;
                    continue;
                }
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                out.push_back(static_cast<char>(c4));
                i += 3;
                continue;
            }
        }
        // Invalid byte — emit replacement character
        out.append("\xEF\xBF\xBD", 3);  // U+FFFD
    }
    return out;
}

/// Serialize a json value to a UTF-8-safe string.  Catches any nlohmann::json
//  exception (including type_error.316) and returns "{}" on failure so the
//  caller never crashes on dirty data.
inline std::string safe_dump(const nlohmann::json& j) {
    try {
        return j.dump();
    } catch (const nlohmann::json::exception&) {
        return "{}";
    } catch (...) {
        return "{}";
    }
}

#endif // COREAI3D_COMMON_HPP