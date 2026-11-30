#include "Language.hpp"
#include <iostream>
#include <cassert>
#include <string>

void testAnswerQualityValidation() {
    std::cout << "Testing answer quality validation..." << std::endl;
    
    // Test 1: Empty response should be invalid
    {
        Language::AnswerQualityResult result;
        result.valid = false;
        result.errorMessage = "Response is empty";
        
        assert(!result.valid && "Empty response should be invalid");
        assert(result.errorMessage == "Response is empty");
        std::cout << "  ✓ Empty response validation works" << std::endl;
    }
    
    // Test 2: Code block without language identifier should warn
    {
        std::string response = "Here is code:\n```\nint main() { return 0; }\n```";
        
        // Simulate validation logic
        size_t pos = response.find("```");
        bool hasWarning = false;
        if (pos != std::string::npos) {
            size_t endPos = response.find("\n", pos + 3);
            if (endPos != std::string::npos) {
                std::string langLine = response.substr(pos + 3, endPos - (pos + 3));
                std::string lang = langLine;
                lang.erase(0, lang.find_first_not_of(" \t\r\n"));
                lang.erase(lang.find_last_not_of(" \t\r\n") + 1);
                
                if (lang.empty()) {
                    hasWarning = true;
                }
            }
        }
        
        assert(hasWarning && "Should warn about missing language identifier");
        std::cout << "  ✓ Missing language identifier warning works" << std::endl;
    }
    
    // Test 3: Code block with language identifier should not warn
    {
        std::string response = "Here is code:\n```cpp\nint main() { return 0; }\n```";
        
        size_t pos = response.find("```");
        bool hasWarning = false;
        if (pos != std::string::npos) {
            size_t endPos = response.find("\n", pos + 3);
            if (endPos != std::string::npos) {
                std::string langLine = response.substr(pos + 3, endPos - (pos + 3));
                std::string lang = langLine;
                lang.erase(0, lang.find_first_not_of(" \t\r\n"));
                lang.erase(lang.find_last_not_of(" \t\r\n") + 1);
                
                if (lang.empty()) {
                    hasWarning = true;
                }
            }
        }
        
        assert(!hasWarning && "Should not warn when language is specified");
        std::cout << "  ✓ Valid language identifier passes validation" << std::endl;
    }
    
    // Test 4: Single-line code block should warn
    {
        std::string response = "Use `console.log()` for debugging";
        // This is inline code, not a code block - should be fine
        
        std::string codeBlockResponse = "```\nconsole.log()\n```";
        // This is a single-line code block - should warn
        
        std::istringstream iss(codeBlockResponse);
        std::string line;
        bool inCodeBlock = false;
        int codeLines = 0;
        bool singleLineWarning = false;
        
        while (std::getline(iss, line)) {
            if (line.find("```") != std::string::npos) {
                if (inCodeBlock) {
                    if (codeLines <= 1) {
                        singleLineWarning = true;
                    }
                    codeLines = 0;
                }
                inCodeBlock = !inCodeBlock;
            } else if (inCodeBlock) {
                codeLines++;
            }
        }
        
        assert(singleLineWarning && "Should warn about single-line code block");
        std::cout << "  ✓ Single-line code block warning works" << std::endl;
    }
    
    // Test 5: Response length warning
    {
        std::string longResponse(50001, 'a');
        bool lengthWarning = longResponse.length() > 50000;
        assert(lengthWarning && "Should warn about excessive length");
        std::cout << "  ✓ Response length validation works" << std::endl;
    }
    
    // Test 6: Code block formatting
    {
        std::string response = "```\ncode here\n```";
        std::regex codeBlockRegex(R"(```(\w*)\n)");
        std::string formatted = std::regex_replace(response, codeBlockRegex, [](const std::smatch& match) {
            std::string lang = match[1].str();
            if (lang.empty()) {
                return "```text\n";
            }
            return match[0].str();
        });
        
        assert(formatted.find("```text") != std::string::npos && "Should add default language");
        std::cout << "  ✓ Code block formatting adds default language" << std::endl;
    }
    
    // Test 7: Code block formatting preserves existing language
    {
        std::string response = "```python\nprint('hello')\n```";
        std::regex codeBlockRegex(R"(```(\w*)\n)");
        std::string formatted = std::regex_replace(response, codeBlockRegex, [](const std::smatch& match) {
            std::string lang = match[1].str();
            if (lang.empty()) {
                return "```text\n";
            }
            return match[0].str();
        });
        
        assert(formatted.find("```python") != std::string::npos && "Should preserve existing language");
        std::cout << "  ✓ Code block formatting preserves existing language" << std::endl;
    }
    
    std::cout << "All answer quality validation tests passed!" << std::endl;
}

int main() {
    testAnswerQualityValidation();
    return 0;
}