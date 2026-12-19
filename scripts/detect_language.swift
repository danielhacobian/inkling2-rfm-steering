import Foundation
import NaturalLanguage

func predict(_ text: String) -> (String, Double) {
    let recognizer = NLLanguageRecognizer()
    recognizer.processString(text)
    guard let best = recognizer.languageHypotheses(withMaximum: 1).first else {
        return ("und", 0.0)
    }
    return (best.key.rawValue, best.value)
}

while let line = readLine() {
    let text = try JSONDecoder().decode(String.self, from: Data(line.utf8))
    let (language, confidence) = predict(text)
    let sentences = text.replacingOccurrences(of: " / ", with: ". ")
    let tokenizer = NLTokenizer(unit: .sentence)
    tokenizer.string = sentences
    var segmentLanguages = Set<String>()
    tokenizer.enumerateTokens(in: sentences.startIndex..<sentences.endIndex) { range, _ in
        let segment = String(sentences[range])
        if segment.filter({ $0.isLetter }).count >= 8 {
            let (lang, score) = predict(segment)
            if score >= 0.8 && (lang == "en" || lang == "es") {
                segmentLanguages.insert(lang)
            }
        }
        return true
    }

    let label: String
    if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        label = "empty"
    } else if segmentLanguages.contains("en") && segmentLanguages.contains("es") {
        label = "mixed"
    } else if confidence < 0.65 || language == "und" {
        label = "uncertain"
    } else if language == "en" || language == "es" {
        label = language
    } else {
        label = "other"
    }
    let result: [String: Any] = ["language": label, "dominant": language, "confidence": confidence]
    let encoded = try JSONSerialization.data(withJSONObject: result)
    print(String(decoding: encoded, as: UTF8.self))
}
