import Foundation
import OSLog
import Security

/// Keychain storage for the OpenAI-compatible API key.
///
/// The key is deliberately kept out of `settings.json` (see `LlmConfig`'s
/// `CodingKeys`): it is a credential, not a preference, and `settings.json`
/// is a plain file in Application Support. The app sandbox grants each app
/// access to its own keychain items without any extra entitlement.
enum APIKeyStore {
    private static let service = "com.aws.fastlang.openai-compatible"
    private static let account = "api-key"
    private static let logger = Logger(subsystem: "com.aws.fastlang", category: "apikeystore")

    /// Returns the stored key, or `nil` when none is saved (or the item is
    /// unreadable, e.g. after a signing identity change).
    static func load() -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess,
              let data = item as? Data,
              let key = String(data: data, encoding: .utf8),
              !key.isEmpty
        else {
            if status != errSecSuccess, status != errSecItemNotFound {
                logger.error("Keychain read failed with status \(status)")
            }
            return nil
        }
        return key
    }

    /// Saves the key, or deletes the stored item when `key` is `nil`/empty.
    /// Logs and swallows Keychain failures: a missing key only means
    /// unauthenticated requests, which the provider surfaces on first use.
    static func save(_ key: String?) {
        let trimmed = key?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]

        if trimmed.isEmpty {
            let status = SecItemDelete(query as CFDictionary)
            if status != errSecSuccess, status != errSecItemNotFound {
                logger.error("Keychain delete failed with status \(status)")
            }
            return
        }

        let data = Data(trimmed.utf8)
        let updateStatus = SecItemUpdate(
            query as CFDictionary,
            [kSecValueData as String: data] as CFDictionary
        )
        if updateStatus == errSecItemNotFound {
            var addQuery = query
            addQuery[kSecValueData as String] = data
            addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
            let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
            if addStatus != errSecSuccess {
                logger.error("Keychain add failed with status \(addStatus)")
            }
        } else if updateStatus != errSecSuccess {
            logger.error("Keychain update failed with status \(updateStatus)")
        }
    }
}
