# Zeek Connection Logs

Zeek conn.log records network connection activity for both TCP and UDP.

Important fields include:

- ts: timestamp of the connection.
- uid: unique Zeek connection identifier.
- id.orig_h and id.resp_h: originator and responder addresses.
- id.orig_p and id.resp_p: originator and responder ports.
- proto: transport protocol.
- service: identified application service.
- duration: connection duration.
- orig_bytes and resp_bytes: payload bytes in each direction.
- conn_state: summarized connection state.
- orig_pkts and resp_pkts: packet counts in each direction.

Connection records describe communication characteristics, not definitive attack labels.

Unusual duration, byte counts, packet ratios, ports, or connection states may deserve investigation. However, an unusual value is not automatically malicious.

The uid and endpoint addresses are useful for investigation and correlation. They should not automatically become model features because they may introduce identifiers or dataset-specific patterns.

Official reference:
https://docs.zeek.org/en/current/reference/logs/conn.html