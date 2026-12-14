.. _communication_configuration:

###########################
Communication Configuration
###########################

FLARE's communication system is based on the CellNet technology.
CellNet supports logical communication. Each site in the system is called a communication cell, or simply a cell.
All cells form a communication network called CellNet and each cell has a unique ID called Fully Qualified Cell Name (FQCN).
Any cell can communicate with any other cells via their FQCNs, regardless how the messages are routed. 

FLARE is a multi-job system in that multiple jobs can be executed at the same time.
When a FLARE system is started, the CellNet consists of the server and one client cell for each site.
All client cells are connected to the server cell. This topology is the backbone of the communication system and cells are called Parent Cells.

When a job is deployed, the job is done by new cells dedicated to the execution of the job, one cell at each site (server and clients).
These cells are called Job Cells which are started when the job is deployed, and stopped when the job is finished.

This communication system provides many powerful features (multiple choices of communication drivers, large message streaming, ad-hoc direct connections, etc.).
However, for these features to work well, they need to be configured properly.

This document describes all aspects that can be configured and how to configure them properly.

The following aspects of the communication system can be configured:

- Parameters of communication drivers
- Selection of gRPC driver implementation (asyncio vs. non-asyncio)
- Configuration of ad-hoc connections
- Configuration of internal connections
- Configuration of Client API Attach listeners
- Messaging parameters

General Configuration
=====================

The communication system is configured with the comm_config.json file. This file is to be maintained by Operation Staff of each FL site (servers and FL clients).
This file must be placed in the site's "local" folder:

``<site_workspace>/local/comm_config.json``

Some aspects of the communication system are configured with simple variables (e.g. max_message_size).
Variables can be defined in comm_config.json or via OS system environment variables.

To define a variable in comm_config.json, simply set it as the first-level element:

.. code-block:: json

  {
    "max_message_size": 2000000000
  }

You can also define the variable using an OS environment variable. The name of the env var the var name converted into uppercase and prefixed with ``NVFLARE_``.
For example, the env var name for max_message_size is: ``NVFLARE_MAX_MESSAGE_SIZE``.

If you define the same variable both in the file and as an environment variable, the value defined in the file takes precedence.

The following is an example of the comm_config.json:

.. code-block:: json

  {
    "allow_adhoc_conns": false,
    "backbone_conn_gen": 2,
    "max_message_size": 2000000000,
    "streaming_max_blob_size": 4294967296,
    "internal": {
      "scheme": "tcp",
      "resources": {
        "host": "localhost"
      }
    },
    "adhoc": {
      "scheme": "tcp",
      "resources": {
        "host": "localhost",
        "secure": false
      }
    },
    "grpc": {
      "options": [
        [
          "grpc.max_send_message_length", 1073741824
        ],
        [
          "grpc.max_receive_message_length", 1073741824
        ],
        [
          "grpc.keepalive_time_ms", 120000
        ],
        [
          "grpc.http2.max_pings_without_data", 0
        ]
      ]
    }
  }


Configuration of Communication Drivers
======================================

A communication driver is identified by its scheme (tcp, http, grpc, etc.).
The details of the driver can be configured with a section named with the scheme in the config file. In the example above, the "grpc" section defines the gRPC driver's options.

Note that different drivers have different configuration parameters.

HTTPS Proxy Configuration
-------------------------

FLARE's secure HTTP transport (``https``) uses WebSockets (``wss``) internally.
For provisioning, select ``scheme: http`` in ``StaticFileBuilder``; secure connections use ``https``.
To connect through an HTTP CONNECT proxy, set these environment variables before starting the client:

.. code-block:: bash

  export wss_proxy=http://proxy.example.org:3128
  export no_proxy=localhost,127.0.0.1

Use ``wss_proxy`` (or ``WSS_PROXY``), rather than ``https_proxy``, because the underlying connection uses WSS.
Add any internal destination hostnames that should bypass the proxy to ``no_proxy``.
Make these variables available to every client process that connects through the proxy.
The proxy must permit CONNECT to the FLARE server's host and port. TLS, including mutual authentication,
remains between the FLARE client and server inside the tunnel.

For a proxy requiring Basic authentication, use a proxy URL of the form
``http://username:password@proxy.example.org:3128``, URL-encoding special characters in the credentials.

GRPC Configuration
------------------

The GRPC driver's details are defined in the "options" section within the "grpc" section. Please see GRPC documentation for details of available options.

Note that since FLARE has built general messaging management for all drivers, you shouldn't need to configure GRPC options in most cases.

GRPC Driver Selection
---------------------

GRPC is the default scheme for communication between FL clients and the server.
FLARE provides two implementations of GRPC drivers, one uses GRPC's asyncio version (AIO), another uses GRPC's non-asyncio version (non-AIO).
The default driver is the non-AIO version.

According to GRPC documentation, the AIO GRPC is slightly more efficient.
But the main advantage is that it can handle many more simultaneous connections on the server side, and there is no need to configure the "num_workers" parameter.

Unfortunately the AIO GRPC client-side library is not stable under difficult network conditions where disconnects happen frequently.
The non-AIO GRPC library seems very stable.

If your network is stable and you have many clients and/or many concurrent jobs, you should consider using the AIO version of the GRPC driver.
This is done by setting use_aio_grpc to true:

``"use_aio_grpc": true``

On the server side if you use the non-AIO gRPC driver, the default maximum number of workers is 100, meaning that there can be at most 100 concurrent connections to the server.
If this is not enough, you will need to use the AIO gRPC driver.

Ad-hoc Connections
==================

By default, all sites only connect to the server. When a site needs to talk to another site, messages will be relayed through the server.
To improve communication speed, it could be configured to allow the two sites to communicate directly, if network policies of the sites permit.
A direct connection between two sites (cells) is called an ad-hoc connection.

First of all, the ad-hoc connection must be enabled. This is done by setting the allow_adhoc_conns variable to true (default value is false).

``"allow_adhoc_conns": true``

Secondly, in the "adhoc" section, you can further specify what scheme to use for ad-hoc connections, as well as resources for establishing the connections.

.. code-block:: json

  {
    "adhoc": {
      "scheme": "tcp",
      "resources": {
        "host": "localhost",
        "secure": false,
        "ports": [8008, 9008]
      }
    }
  }

In this example, we use tcp for ad-hoc connections, and we will listen on port number 8008 or 9008.
Note that the ad-hoc connection's port number is dynamically determined based on the port information in the config.

Ad-hoc connections have the following limitations:

- They do not work well in environments with firewalls that only allow pre-defined ports. The listener may use a dynamically assigned port, so the connection can be blocked by firewall rules.
- They are only a communication optimization. They are best-effort only, and the direct connection may not be created if the network environment does not allow it.
- They are created on demand only after CellNet sees the first message from the target cell. Because establishing the ad-hoc connection takes time, there can be an initial delay before messages start going through the direct path.

Config Properties
-----------------

Scheme
^^^^^^

You specify the communication driver with the "scheme" property. Available schemes are grpc, http and tcp.

If not specified, the default scheme is "tcp".

Host
^^^^

You specify the host of the connection with the "host" property. This value is part of the URL for the connector to connect to.

Secure
^^^^^^

The "secure" property to specifies whether the ad-hoc connections will use SSL.

Note that if secure is set to true for a site, then the site must have a "server certificate", even if the site is a FL Client.
The site's "server certificate" is generated during the provision process, if you configure the "listening_host" property for the site in project.yml.

In secure communication mode, this host name must match the Common Name of the site's "server certificate", which is the same as the "listening_host" property for the site in project.yml.

The default value of "secure" is false.

Port Numbers
^^^^^^^^^^^^

You can specify port numbers to be used for connecting to the host. If not specified, an available port number will be dynamically assigned at the time the ad-hoc listener is created.

To specify a single port number using the "port" property:

``"port": 8008``
	
To specify a list of port numbers using the "ports" property:

``"ports": [8008, 8009, 8010]``

To specify a list of port number ranges using the "ports" property. The following example specifies two ranges of port numbers, one from 8008 to 9008, another from 18000 to 19000.

``"ports": [8008-9008, 18000-19000]``


Internal Connections
====================

As described earlier, job cells are started when a job is deployed. There is one job cell at each site (server and FL clients).
Job cells at one site are connected to the Parent cell of the same site. Such job-cell/parent-cell connections are called internal connections, since they are internal within the same site.

By default, internal connections use tcp drivers on dynamically determined port numbers.
Since internal connections are used between processes running on the same host, they don't require SSL.

If this default setup does not work for you, you can configure it to your liking in the "internal" section. For example:

.. code-block:: json

  {
    "internal": {
      "scheme": "grpc",
      "resources": {
        "host": "localhost",
        "secure": false,
        "ports": [8008, 9008]
      }
    }
  }

In this example, we changed to use "grpc" as the communication scheme.

The syntax and meanings of the properties are exactly the same as the "adhoc" configurations.

.. _client_api_attach_configuration:

Client API Attach Routing
=========================

Client API Attach lets an independently started trainer connect to a running
Client Job (CJ). Network Attach uses the site's existing ``internal`` Client
Parent (CP) listener. Only protected shared-file Attach creates a dedicated,
job-lifetime CJ listener from the ``client_api_attach`` section.

Do not configure a network driver under ``client_api_attach``; the backend
rejects it. Changing a shared-file ``client_api_attach`` entry requires
restarting the site.

Shared-Filesystem Attach
------------------------

Use the ``shared-file`` driver when the CJ and trainer share a filesystem. Both
processes must see ``root_dir`` at the same absolute path.

.. code-block:: json

  {
    "client_api_attach": {
      "scheme": "shared-file",
      "resources": {
        "root_dir": "/absolute/shared/nvflare-client-api-attach",
        "connection_security": "clear"
      }
    }
  }

Filesystem ownership and permissions form the peer-access boundary. Use a
dedicated, non-world-writable root and restrict its group to the intended site
and trainer principals. The filesystem must support coherent atomic rename and
working cross-node POSIX advisory locks.

Shared-file Attach supports trainer-first or job-first startup. The CJ publishes
its dynamic listener URL under a locked rendezvous claim keyed by site name and
``attach_id``.

Network Attach through the CP
-----------------------------

When the trainer cannot share a filesystem with the CJ, connect it to the
existing CP listener described by ``internal``. No dynamic CJ listener,
job-specific server certificate/key, fixed Attach port, or ``listening_host``
is required. A secure trainer profile uses the provisioned site CA/client
certificate/key for Cell authentication and end-to-end message protection.

.. code-block:: json

  {
    "schema_version": 1,
    "execution_mode": "attach",
    "attach_id": "trainer_a",
    "site_name": "site-1",
    "connect_url": "stcp://site-1.example.com:8004",
    "connection_security": "mtls",
    "secure_mode": true,
    "ca_cert": "/absolute/path/to/site/startup/rootCA.pem",
    "job_wait_timeout": null
  }

``connect_url`` and ``connection_security`` must match the CP listener. Keep
``client.crt`` and ``client.key`` beside ``rootCA.pem``. The stable CP-child
trainer identity can start before the job and bind the dynamic CJ through
authenticated ``SESSION_OPEN``; the trainer never receives the site's server
bearer token.

Prepared Docker, Kubernetes, and Slurm parents use ``stcp`` with mTLS by
default. To opt out on a trusted, isolated network, set
``parent.internal_connection_security: clear`` for Docker/Kubernetes or
``job_launcher.internal_connection_security: clear`` for Slurm, then use
``tcp`` with ``connection_security="clear"``.

See :ref:`client_api_attach` for job and trainer configuration.

Messaging Parameters
====================

FLARE's messaging functions should work well with default configuration settings. However you may find it necessary to tune some parameters under some circumstances.
This section describes all parameters that you can configure.
                                                                   
The messaging parameters can be specified in <site_workspace>/local/comm_config.json file as first-level elements, or by using environment variables as described in the beginning of this document.

This is an example of comm_config.json with the fixed default values. Parameters
whose defaults are derived from other settings, such as ``streaming_max_out_seq_chunks``,
are intentionally omitted.

.. code-block:: json

  {
    "comm_driver_path": "",
    "heartbeat_interval": 60,
    "tcp_no_delay": true,
    "tls_verify_hostname": false,
    "streaming_chunk_size": 1048576,
    "streaming_max_blob_size": 4294967296,
    "streaming_read_timeout": 300,
    "streaming_window_size": 67108864,
    "streaming_ack_interval": 16777216,
    "streaming_ack_wait": 300,
    "streaming_ack_progress_timeout": 60.0,
    "streaming_reliable": false,
    "streaming_retry_wait": 5.0,
    "streaming_retry_timeout": 60.0,
    "streaming_retry_max_pending_bytes": 134217728
  }

When large amount of data are exchanged on busy hosts like in LLM training, following parameters are recommended in <site_workspace>/local/comm_config.json on both servers and clients,

.. code-block:: json

  {
    "streaming_read_timeout": 3000,
    "streaming_ack_wait": 6000
  }

The communication_timeout parameter should be adjusted as following on clients in <site_workspace>/local/resources.json,

.. code-block:: json

  {
    "format_version": 2,
    "client": {
      "communication_timeout": 6000
    }
  }

Here are the detailed description of each messaging parameter,

comm_driver_path
----------------

FLARE supports custom communication drivers. The paths to search for the drivers need to be configured using parameter "comm_driver_path".
The parameter should be a list separated by colon. For example,

``"comm_driver_path": "/opt/drivers:/home/nvflare/drivers"``

heartbeat_interval
------------------

To keep each heartbeat-capable connection alive, FLARE periodically sends a short
PING message, even while receiving application data. The peer responds with PONG.
Incoming traffic does not postpone PINGs: during a long one-way transfer, reverse
heartbeats keep the sender's receive deadline from expiring while its own control
frames wait behind the outgoing DATA frame.

This is controlled through the parameter "heartbeat_interval". The unit is seconds
and the default value is 60.

sfm_receive_idle_timeout
------------------------

F3 closes an established cleartext TCP (``tcp``) or async TCP (``atcp``)
connection when it has not received any frame or byte-stream progress within
``sfm_receive_idle_timeout`` seconds. The default is three times
``heartbeat_interval`` (180 seconds with the default interval).
The peer advertises its periodic heartbeat interval in the handshake. The
connection's effective deadline is at least three times that interval, even if
``sfm_receive_idle_timeout`` is configured lower, so peers with different
heartbeat settings can complete long one-way transfers. The deadline also has
a 15-second minimum to allow three heartbeat scan periods. Set the timeout to
``0`` to disable expiry. Expiry closes the transport and lets an active
connector retry; it does not decide job failure.
If the close worker cannot start or the close attempt raises, a later scan
retries the expired connection. Only one close attempt runs at a time.

Receive-idle expiry requires a driver that advertises both heartbeat support
and receive-progress reporting, and a peer that advertises a positive periodic
heartbeat interval in its handshake. Older peers that omit this optional
capability retain their existing behavior: they can remain silent while
receiving a long DATA frame, so enabling expiry for them could disconnect a
healthy transfer.

TLS connections (``stcp`` and ``satcp``) are exempt: readers observe decrypted
bytes only after a complete TLS record arrives. A partial encrypted record can
make progress without refreshing the receive timestamp. Receive expiry remains
disabled until progress below TLS record assembly can be observed safely.

The gRPC, async gRPC, HTTP, and file drivers also lack byte-progress reporting
and are exempt, even when this setting is configured.
They can deliver a complete frame after a long transfer; applying a deadline
without progress reporting could disconnect a healthy peer. Silent-peer
detection for these drivers remains unsupported by this setting.

tcp_no_delay
------------

Whether the TCP driver disables Nagle's algorithm (sets TCP_NODELAY) on its connections. The default is ``true``.

Request/reply exchanges send small frames in a ping-pong pattern. With Nagle's algorithm enabled, each small frame can be
delayed by the peer's delayed-ACK timer, adding tens to hundreds of milliseconds per exchange on real networks. Bulk
streaming chunks are large, so disabling Nagle does not increase small-packet load on the data path. Set to ``false`` to
restore the previous behavior. This setting only affects the tcp/stcp drivers; the gRPC and asyncio-based drivers already
disable Nagle by default.

tls_verify_hostname
-------------------

Whether a TLS client checks that the server certificate is valid for the host it connects to. When omitted,
gRPC and asynchronous gRPC check the host name, while TCP and HTTP verify the certificate against the CA only.
Set to ``true`` once the listener certificates carry the names this site uses. See :ref:`Communication Security <communication_security>`.

``"heartbeat_interval": 30``

This parameter needs to be changed if the network closes idle connection too aggressively.

FLARE supports streaming of large messages. With streaming, the message is sliced into chunks and each chunk is sent as an individual message.
On the receiving end, the chunks are combined into the original large message. The following parameters control the general streaming behavior,

streaming_chunk_size
--------------------

The chunk size in bytes. The default value is 1M. When deciding chunk size the following factors must be considered:
- Each chunk is sent with headers so there is some overhead (around 50 bytes) so try to avoid small chunks (< 1K).
- The relaying server has to buffer the whole chunk so the memory usage will be higher with bigger chunks.

streaming_max_blob_size
-----------------------

The maximum total size in bytes of a received blob stream. The default value is 4294967296 (4 GiB).
This limit is enforced before pre-allocating a declared-size blob and while buffering a blob whose size is not declared up front.

This parameter is separate from ``max_message_size``. ``max_message_size`` limits each individual frame, while
``streaming_max_blob_size`` limits the total blob size across all streamed chunks.

streaming_read_timeout
----------------------

The receiver of streaming times out after this value while waiting for the next chunk. The unit is seconds and the default is 300.

This timeout is used to detect dead senders. On a very slow network or extremely busy host, this value may need to be increased.

streaming_max_out_seq_chunks
----------------------------

The chunks may arrive on the receiving end out of sequence. 
The receiver keeps out-of-sequence chunks in a reassembly buffer while waiting for the expected chunk to arrive.
The streaming terminates with error if the number of chunks in the reassembly buffer is larger than this value.

When this parameter is unset, the limit is derived from the effective streaming window and chunk sizes, with a minimum
fallback of 16 chunks and a peer-derived ceiling of 1024. An explicitly configured value is a hard receiver-side maximum
and is not increased to match a sender's window. Configure it only when a fixed memory-control limit is required, and
ensure that it can accommodate the number of chunks allowed by the streaming window.

The streaming implements a sliding-window protocol for flow-control. The receiver sends ACKs after the chunks are retrieved by the reader.
The window is all the chunks sent but not being acknowledged by the receiver. Once the window reaches a certain size, the sender pauses and waits for more ACKs.
Following parameters are used to control the flow-control behavior.

streaming_window_size
---------------------

The sliding window size in bytes. The default is 64M.

The larger the window size, the smoother the flow of data  but the memory usage will be higher.

streaming_ack_interval
----------------------

This parameter controls how often the receiver sends ACKs to the sender.
The unit is bytes and the default value is 16M (1/4 of the default window size).

The smaller the value, the smoother the sliding window moves, however it generates more messages.
The sender includes its streaming chunk size, window size, ACK interval, and retry pending-byte
limit in the first stream message. The receiver uses those values for the stream so flow-control
settings remain consistent when the endpoints have different configurations. When communicating
with an older sender that does not include these headers, the receiver uses its local configuration.

streaming_ack_wait
------------------

The maximum number of seconds that the sender may remain blocked by its flow-control window.
The default value is 300 seconds.

This limit applies to one blocked-window wait and does not reset merely because a partial ACK advances within that window.
The sender also enforces ``streaming_ack_progress_timeout``, so a stalled stream stops when either timeout expires.

streaming_ack_progress_timeout
------------------------------

The sender records the time of the most recent ACK progress. While blocked by its flow-control window, it stops the stream
if no ACK progress has occurred for this number of seconds. The default value is 60.0 seconds. An increase in the
acknowledged byte offset, or the acknowledged sequence number for reliable streaming, counts as progress and resets the
timestamp. With the defaults, a stalled stream normally stops after 60 seconds without ACK progress, before the
300-second ``streaming_ack_wait`` expires.

streaming_reliable
------------------

Whether the streaming sender retries chunks that fail to send or have not been acknowledged.
The default value is ``false`` so mixed-version deployments continue to interoperate during rolling upgrades.

Set this to ``true`` on sites that support reliable streaming, or pass an explicit per-call reliable setting when using the streaming APIs.

streaming_retry_wait
--------------------

The number of seconds that a reliable streaming sender waits before retrying an unacknowledged chunk.
The default value is 5 seconds.

streaming_retry_timeout
-----------------------

The maximum number of seconds that a reliable streaming sender keeps retrying an unacknowledged chunk before failing the stream.
The default value is 60 seconds.

streaming_retry_max_pending_bytes
---------------------------------

The maximum total payload bytes that a reliable streaming sender keeps in memory for retry.
The default value is 128M, or twice ``streaming_window_size`` when a custom window is larger than 64M.

Set this to 0 or a negative value to disable the retry pending-byte limit.
