# Third-party code

The training foundation is [JustinoChan/AscensionAI](https://github.com/JustinoChan/AscensionAI),
MIT, copyright Justin Chan, pinned to commit `b34a2cd80088222be0a46285aee8e22aebf2ef55`.
It is stored under `external/AscensionAI/`, including its original LICENSE and
the bundled `spirecomm` license. The wrapper, isolated runtime, deterministic
game-seed scheduling, protocol recordings and project control are local additions.

CommunicationMod v1.2.1 is downloaded from ForgottenArbiter's official GitHub
release and verified against SHA256
`12b99249eccfd5245ddb0b6b7575e1a1dfba0ce0ed6fad5bd5bbd4a303897ef5`.
ModTheSpire and BaseMod are copied from the user's existing Workshop installation.

Headless training uses the MIT-licensed [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed)
fork of gamerpuppy/sts_lightspeed, revision `482b3ef29c93746ada7d6fd0fd16885d7cc30b1f`.
The source and its license are kept locally under `runtime/sts_lightspeed/`.

Local `runtime/` contains assets copied from the user's own game installation.
Do not redistribute that directory or include it in a source-code archive.
