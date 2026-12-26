# Digital Evidence, Acquisition, and Chain of Custody

## Digital Evidence Preservation and Integrity
Digital evidence is defined under forensic science as information of probative value stored or transmitted in binary form. Forensic acquisition mandates that the original storage medium must be protected against alteration, overwriting, or electromagnetic degradation.
- **Cryptographic Hashing**: Upon initial evidence ingestion, a cryptographic message digest (SHA-256 or SHA-512) must be computed immediately. Any subsequent modification of a single bit alters the hash value entirely (avalanche effect).
- **Bit-Stream Forensic Imaging**: Physical acquisition requires creating exact bit-level disk or container clones before any analysis begins. Working copies are utilized for all subsequent diagnostic and ML inference tasks to preserve the pristine evidentiary source.
- **Evidence Handling Workflow**: Standard operating procedure involves four sequential stages: (1) Identification and Isolation, (2) Preservation and Cryptographic Sealing, (3) Automated and Human Forensic Analysis, and (4) Presentation and Reporting.

## Chain of Custody Documentation
Chain of custody constitutes the chronological documentation showing the receipt, custody, transfer, analysis, and disposition of digital evidence.
- Under SWGDE and ISO/IEC 27037 standards, every examiner, automated pipeline step, machine identity, software release version, and analysis timestamp must be permanently logged in tamper-evident records.
- If the chain of custody is broken, or if ingestion hashes do not match the post-analysis verification hashes, the probative weight of the digital evidence is severely compromised in legal proceedings.
