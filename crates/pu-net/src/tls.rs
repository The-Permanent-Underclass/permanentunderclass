//! RFC 7250 raw public keys. No X.509 parsing, trust stores, SNI, resumption,
//! early data, or fallback certificate types.
use crate::{stream::TimedSocket, NetError, NodeIdentity};
use ed25519_dalek::{Signature, Signer as _, VerifyingKey};
use rustls::{
    client::{
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        AlwaysResolvesClientRawPublicKeys, Resumption,
    },
    pki_types::{alg_id, CertificateDer, ServerName, UnixTime},
    server::{
        danger::{ClientCertVerified, ClientCertVerifier},
        AlwaysResolvesServerRawPublicKeys,
    },
    sign::{public_key_to_spki, CertifiedKey, Signer, SigningKey},
    CertificateError, ClientConfig, ClientConnection, Connection, DigitallySignedStruct,
    DistinguishedName, Error, ServerConfig, ServerConnection, SignatureAlgorithm, SignatureScheme,
    Stream,
};
use std::{
    fmt,
    io::{self, Read, Write},
    sync::Arc,
};

const SCHEME: SignatureScheme = SignatureScheme::ED25519;

fn spki(key: &[u8; 32]) -> CertificateDer<'static> {
    CertificateDer::from(public_key_to_spki(&alg_id::ED25519, key).as_ref().to_vec())
}

struct LocalKey(Arc<ed25519_dalek::SigningKey>);
impl fmt::Debug for LocalKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LocalKey")
    }
}

impl SigningKey for LocalKey {
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ED25519
    }
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SCHEME)
            .then(|| Box::new(Self(self.0.clone())) as Box<dyn Signer>)
    }
}

impl Signer for LocalKey {
    fn scheme(&self) -> SignatureScheme {
        SCHEME
    }
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        Ok(self.0.sign(message).to_bytes().to_vec())
    }
}

fn credentials(id: &NodeIdentity) -> Arc<CertifiedKey> {
    Arc::new(CertifiedKey::new(
        vec![spki(&id.public_key())],
        Arc::new(LocalKey(id.0.clone())),
    ))
}

struct Pin(VerifyingKey);
impl fmt::Debug for Pin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Pin")
    }
}

impl Pin {
    fn new(key: &[u8; 32]) -> Result<Arc<Self>, NetError> {
        let key = VerifyingKey::from_bytes(key).map_err(|_| NetError::PinnedKeyMismatch)?;
        if key.is_weak() {
            return Err(NetError::PinnedKeyMismatch);
        }
        Ok(Arc::new(Self(key)))
    }

    fn check(&self, cert: &CertificateDer<'_>, chain: &[CertificateDer<'_>]) -> Result<(), Error> {
        if !chain.is_empty() || cert.as_ref() != spki(self.0.as_bytes()).as_ref() {
            return Err(CertificateError::ApplicationVerificationFailure.into());
        }
        Ok(())
    }
}

impl ServerCertVerifier for Pin {
    fn requires_raw_public_keys(&self) -> bool {
        true
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SCHEME]
    }
    fn verify_server_cert(
        &self,
        cert: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        ocsp: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        if !ocsp.is_empty() {
            return Err(CertificateError::BadEncoding.into());
        }
        self.check(cert, chain)?;
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(CertificateError::BadSignature.into())
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        sig: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        self.check(cert, &[])?;
        if sig.scheme != SCHEME {
            return Err(CertificateError::BadSignature.into());
        }
        let signature =
            Signature::from_slice(sig.signature()).map_err(|_| CertificateError::BadSignature)?;
        self.0
            .verify_strict(message, &signature)
            .map_err(|_| CertificateError::BadSignature)?;
        Ok(HandshakeSignatureValid::assertion())
    }
}

impl ClientCertVerifier for Pin {
    fn requires_raw_public_keys(&self) -> bool {
        true
    }
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SCHEME]
    }
    fn verify_client_cert(
        &self,
        cert: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        self.check(cert, chain)?;
        Ok(ClientCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(CertificateError::BadSignature.into())
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        sig: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        ServerCertVerifier::verify_tls13_signature(self, message, cert, sig)
    }
}

pub(crate) fn client(id: &NodeIdentity, peer: &[u8; 32]) -> Result<Connection, NetError> {
    let mut config = ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .map_err(|_| NetError::TlsHandshake)?
    .dangerous()
    .with_custom_certificate_verifier(Pin::new(peer)?)
    .with_client_cert_resolver(Arc::new(AlwaysResolvesClientRawPublicKeys::new(
        credentials(id),
    )));
    config.enable_sni = false;
    config.resumption = Resumption::disabled();
    // rustls requires a cache key even without SNI or session caching.
    let name = ServerName::try_from("pu.invalid").map_err(|_| NetError::TlsHandshake)?;
    ClientConnection::new(Arc::new(config), name)
        .map(Connection::Client)
        .map_err(|_| NetError::TlsHandshake)
}

pub(crate) fn server(id: &NodeIdentity, peer: &[u8; 32]) -> Result<Connection, NetError> {
    let mut config = ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .map_err(|_| NetError::TlsHandshake)?
    .with_client_cert_verifier(Pin::new(peer)?)
    .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(
        credentials(id),
    )));
    config.send_tls13_tickets = 0;
    ServerConnection::new(Arc::new(config))
        .map(Connection::Server)
        .map_err(|_| NetError::TlsHandshake)
}

fn handshake_error(err: io::Error) -> NetError {
    match err.get_ref().and_then(|e| e.downcast_ref::<Error>()) {
        Some(
            Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure)
            | Error::AlertReceived(rustls::AlertDescription::AccessDenied),
        ) => NetError::PinnedKeyMismatch,
        _ => NetError::TlsHandshake,
    }
}

pub(crate) struct Channel {
    conn: Connection,
    pub(crate) socket: TimedSocket,
}

impl Channel {
    pub(crate) fn establish(
        mut conn: Connection,
        mut socket: TimedSocket,
    ) -> Result<Self, NetError> {
        conn.complete_io(&mut socket).map_err(handshake_error)?;
        if conn.is_handshaking()
            || conn.protocol_version() != Some(rustls::ProtocolVersion::TLSv1_3)
        {
            return Err(NetError::TlsHandshake);
        }
        // TLS 1.3 clients finish locally before the server checks CertificateVerify.
        // Wait for an authenticated acceptance byte before exposing PU01 writes.
        let mut channel = Self { conn, socket };
        if matches!(channel.conn, Connection::Server(_)) {
            channel
                .write_all(&[1])
                .and_then(|_| channel.flush())
                .map_err(handshake_error)?;
        } else {
            let mut accepted = [0];
            channel.read_exact(&mut accepted).map_err(handshake_error)?;
            if accepted != [1] {
                return Err(NetError::TlsHandshake);
            }
        }
        Ok(channel)
    }

    pub(crate) fn close(&mut self) -> io::Result<()> {
        self.conn.send_close_notify();
        self.flush()
    }
}

impl Read for Channel {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match &mut self.conn {
            Connection::Client(c) => Stream::new(c, &mut self.socket).read(buf),
            Connection::Server(c) => Stream::new(c, &mut self.socket).read(buf),
        }
    }
}
impl Write for Channel {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match &mut self.conn {
            Connection::Client(c) => Stream::new(c, &mut self.socket).write(buf),
            Connection::Server(c) => Stream::new(c, &mut self.socket).write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match &mut self.conn {
            Connection::Client(c) => Stream::new(c, &mut self.socket).flush(),
            Connection::Server(c) => Stream::new(c, &mut self.socket).flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_keys_reject_extra_chain_malformed_spki_and_weak_pin() {
        let public = NodeIdentity::generate().unwrap().public_key();
        let pin = Pin::new(&public).unwrap();
        assert!(pin.check(&spki(&public), &[spki(&public)]).is_err());
        assert!(pin
            .check(&CertificateDer::from(public.as_slice()), &[])
            .is_err());
        assert!(Pin::new(&[0; 32]).is_err());
    }

    #[test]
    fn copied_pinned_spki_without_signing_key_fails_certificate_verify() {
        let victim = NodeIdentity::generate().unwrap();
        let attacker = NodeIdentity::generate().unwrap();
        let mut forged = credentials(&attacker);
        Arc::get_mut(&mut forged).unwrap().cert = vec![spki(&victim.public_key())];
        let config = ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_client_cert_verifier(Pin::new(&attacker.public_key()).unwrap())
        .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(forged)));
        let mut impostor = ServerConnection::new(Arc::new(config)).unwrap();
        let mut client = client(&attacker, &victim.public_key()).unwrap();
        let mut hello = Vec::new();
        client.write_tls(&mut hello).unwrap();
        impostor.read_tls(&mut hello.as_slice()).unwrap();
        impostor.process_new_packets().unwrap();
        let mut reply = Vec::new();
        while impostor.wants_write() {
            impostor.write_tls(&mut reply).unwrap();
        }
        client.read_tls(&mut reply.as_slice()).unwrap();
        assert!(matches!(
            client.process_new_packets(),
            Err(Error::InvalidCertificate(CertificateError::BadSignature))
        ));
    }
}
