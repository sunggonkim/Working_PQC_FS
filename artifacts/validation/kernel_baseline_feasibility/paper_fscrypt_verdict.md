# fscrypt Paper Verdict

- Overall pass: `true`
- Parent B1 gate closed: `true`
- Measured row: `false`
- Environment-blocked row: `true`
- Blocking reasons: `noninteractive_sudo_unavailable, kernel_config_fs_encryption_disabled, root_ext4_encrypt_feature_not_enabled, fscrypt_status_nonzero`
- Kernel CONFIG_FS_ENCRYPTION: `not_set`
- Paper marks unavailable: `true`
- Dangerous paper claims: `0`

## Paper fscrypt Lines

- `Paper/10_Discussion_and_Limitations.tex:8` Deployment scope is narrow: plaintext, gocryptfs, dm-crypt, and AEGIS-Q are measured, while fscrypt is environment-blocked and unavailable with proof rather than a measured row (kernel config and root ext4 encrypt feature).  AEGIS-Q covers read/write/\texttt{fsync}, scoped rename, directory \texttt{fsync}, elastic background writes and append-log/cache-manifest remounts, and bounded writer races; it is not a general POSIX filesystem and excludes shared \texttt{mmap}/\texttt{msync}, full POSIX edge cases, broad application concurrency, and full cross-SoC portability.  The crash matrix covers selected daemon/app cut points and loopback lower-block faults, not physical power-loss or kernel-crash certification.
- `Paper/1_Introduction.tex:24` gocryptfs/fscrypt & \cmark & \xmark & \xmark & File-encryption baselines\\

## Non-Claims

- AEGIS-Q is faster than fscrypt.
- AEGIS-Q has an fscrypt speedup.
- The paper reports an fscrypt MiB/s row without a measured frozen-contract artifact.
