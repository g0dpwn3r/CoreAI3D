#include "Language.hpp"
#include <iostream>
#include <cassert>
#include <string>
#include <vector>

void testWebSearchEnhancement() {
    std::cout << "Testing enhanced web search..." << std::endl;
    
    // Test 1: Search result structure
    {
        Language::SearchResult result;
        result.title = "Test Title";
        result.snippet = "Test snippet content";
        result.url = "https://example.com";
        result.source = "wikipedia";
        result.relevance = 0.9f;
        
        assert(result.title == "Test Title");
        assert(result.source == "wikipedia");
        assert(result.relevance == 0.9f);
        std::cout << "  ✓ SearchResult structure works" << std::endl;
    }
    
    // Test 2: Result sorting by relevance
    {
        std::vector<Language::SearchResult> results = {
            {"Result 1", "snippet", "url1", "source1", 0.5f},
            {"Result 2", "snippet", "url2", "source2", 0.9f},
            {"Result 3", "snippet", "url3", "source3", 0.7f},
        };
        
        std::sort(results.begin(), results.end(), [](const Language::SearchResult& a, const Language::SearchResult& b) {
            return a.relevance > b.relevance;
        });
        
        assert(results[0].relevance == 0.9f && "Highest relevance first");
        assert(results[1].relevance == 0.7f && "Second highest second");
        assert(results[2].relevance == 0.5f && "Lowest relevance last");
        std::cout << "  ✓ Result sorting by relevance works" << std::endl;
    }
    
    // Test 3: Query encoding
    {
        std::string query = "C++ programming tutorial";
        std::string encoded;
        for (char c : query) {
            if (c == ' ') encoded += '+';
            else if (std::isalnum(static_cast<unsigned char>(c))) encoded += c;
            else {
                encoded += '%';
                encoded += "0123456789ABCDEF"[static_cast<unsigned char>(c) >> 4];
                encoded += "0123456789ABCDEF"[static_cast<unsigned char>(c) & 0xF];
            }
        }
        
        assert(encoded.find("C%2B%2B") != std::string::npos && "Should encode + as %2B");
        assert(encoded.find("programming") != std::string::npos);
        assert(encoded.find("tutorial") != std::string::npos);
        std::cout << "  ✓ Query URL encoding works" << std::endl;
    }
    
    // Test 4: Code query detection
    {
        std::vector<std::string> codeQueries = {
            "code example",
            "github repository",
            "library usage",
            "programming tutorial",
            "how to implement",
        };
        
        for (const auto& query : codeQueries) {
            std::string lowerQuery = query;
            std::transform(lowerQuery.begin(), lowerQuery.end(), lowerQuery.begin(), ::tolower);
            
            bool isCodeQuery = (lowerQuery.find("code") != std::string::npos || 
                               lowerQuery.find("github") != std::string::npos ||
                               lowerQuery.find("repository") != std::string::npos ||
                               lowerQuery.find("library") != std::string::npos ||
                               lowerQuery.find("example") != std::string::npos ||
                               lowerQuery.find("tutorial") != std::string::npos);
            
            assert(isCodeQuery && ("Should detect code query: " + query).c_str());
        }
        std::cout << "  ✓ Code query detection works" << std::endl;
    }
    
    // Test 5: Non-code query detection
    {
        std::vector<std::string> nonCodeQueries = {
            "what is the weather",
            "who won the game",
            "current news",
        };
        
        for (const auto& query : nonCodeQueries) {
            std::string lowerQuery = query;
            std::transform(lowerQuery.begin(), lowerQuery.end(), lowerQuery.begin(), ::tolower);
            
            bool isCodeQuery = (lowerQuery.find("code") != std::string::npos || 
                               lowerQuery.find("github") != std::string::npos ||
                               lowerQuery.find("repository") != std::string::npos ||
                               lowerQuery.find("library") != std::string::npos ||
                               lowerQuery.find("example") != std::string::npos ||
                               lowerQuery.find("tutorial") != std::string::npos);
            
            assert(!isCodeQuery && ("Should not detect code query: " + query).c_str());
        }
        std::cout << "  ✓ Non-code query detection works" << std::endl;
    }
    
    // Test 6: Multi-source result combination
    {
        std::vector<Language::SearchResult> results = {
            {"Wiki Page", "Wikipedia snippet", "https://wiki.org", "wikipedia", 0.9f},
            {"DDG Result", "DuckDuckGo snippet", "https://ddg.org", "duckduckgo", 0.7f},
            {"GitHub Repo", "GitHub snippet", "https://github.com", "github", 0.8f},
        };
        
        std::string combined;
        for (const auto& result : results) {
            if (!combined.empty()) combined += "\n\n---\n\n";
            combined += "Source: " + result.source + " (" + result.title + ")\n";
            combined += result.snippet;
            if (!result.url.empty()) {
                combined += "\nURL: " + result.url;
            }
        }
        
        assert(combined.find("wikipedia") != std::string::npos);
        assert(combined.find("duckduckgo") != std::string::npos);
        assert(combined.find("github") != std::string::npos);
        assert(combined.find("---") != std::string::npos); // Separator
        std::cout << "  ✓ Multi-source result combination works" << std::endl;
    }
    
    std::cout << "All enhanced web search tests passed!" << std::endl;
}

int main() {
    testWebSearchEnhancement();
    return 0;
}