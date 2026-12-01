package auth

import (
	"strings"

	"github.com/zalando/go-keyring"
)

const (
	keychainService = "openinfer-studio"
	keychainUser    = "huggingface-token"
)

// StoreSecret saves an arbitrary named secret in the OS credential vault
// (Secret Service / Keychain / Credential Manager).
func StoreSecret(name, value string) error {
	return keyring.Set(keychainService, name, value)
}

// LoadSecret retrieves a named secret, returning "" when absent or when the
// OS vault is unavailable.
func LoadSecret(name string) string {
	v, err := keyring.Get(keychainService, name)
	if err != nil {
		return ""
	}
	return v
}

// DeleteSecret removes a named secret from the OS credential vault.
func DeleteSecret(name string) error {
	err := keyring.Delete(keychainService, name)
	if err == keyring.ErrNotFound {
		return nil
	}
	return err
}

// IsSensitiveKey reports whether an environment variable or HTTP header name
// looks like it holds a credential that must live in the OS keychain rather
// than SQLite or logs.
func IsSensitiveKey(name string) bool {
	k := strings.ToLower(strings.TrimSpace(name))
	if k == "" {
		return false
	}
	for _, needle := range []string{
		"token", "secret", "password", "passwd", "pwd",
		"api_key", "apikey", "api-key", "access_key", "private_key",
		"auth", "bearer", "cookie", "credential", "session", "key",
	} {
		if strings.Contains(k, needle) {
			return true
		}
	}
	return false
}

// StoreHuggingFaceToken saves the HF token in the OS credential vault
// (Secret Service / Keychain / Credential Manager).
func StoreHuggingFaceToken(token string) error {
	return StoreSecret(keychainUser, token)
}

// LoadHuggingFaceToken retrieves the token, returning "" when absent or when
// the vault is unavailable (the app still works for public repositories).
func LoadHuggingFaceToken() string {
	return LoadSecret(keychainUser)
}

// DeleteHuggingFaceToken removes the stored token.
func DeleteHuggingFaceToken() error {
	return DeleteSecret(keychainUser)
}
