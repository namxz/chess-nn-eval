#include "../include/board.hpp"

#include <cctype>
#include <sstream>


const std::string STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

Board::Board() {
    clear();
    setStartingPosition();
}

void Board::clear() {
    pieces_.fill(0ULL);
    colours_.fill(0ULL);
    mailbox_.fill(Piece::NONE);

    sideToMove_ = Colour::WHITE;
    castling_ = CastlingRights::NONE;
    epSquare_ = Square::SQ_NONE;
    halfmoveClock_ = 0;
    fullmoveNumber_ = 1;
}

void Board::putPiece(Piece p, Square s) {
    if (p == Piece::NONE || s == Square::SQ_NONE) return;

    size_t pIdx = static_cast<size_t>(p);
    size_t cIdx = static_cast<size_t>(colourOf(p));

    setBit(pieces_[pIdx], s);
    setBit(colours_[cIdx], s);
    mailbox_[static_cast<size_t>(s)] = p;
}

Bitboard Board::pieces(PieceType pt) const {
    if (pt == PieceType::NONE) return 0ULL;
    Piece wPiece = makePiece(Colour::WHITE, pt);
    Piece bPiece = makePiece(Colour::BLACK, pt);
    return pieces_[static_cast<size_t>(wPiece)] | pieces_[static_cast<size_t>(bPiece)];
}

Bitboard Board::pieces(Colour c, PieceType pt) const {
    if (c == Colour::NONE || pt == PieceType::NONE) return 0ULL;
    Piece p = makePiece(c, pt);
    return pieces_[static_cast<size_t>(p)];
}

// Helper function to map a character to a Piece enum
static Piece charToPiece(char c) {
    switch (c) {
        case 'P':
            return Piece::W_PAWN;
        case 'N':
            return Piece::W_KNIGHT;
        case 'B':
            return Piece::W_BISHOP;
        case 'R':
            return Piece::W_ROOK;
        case 'Q':
            return Piece::W_QUEEN;
        case 'K':
            return Piece::W_KING;

        case 'p':
            return Piece::B_PAWN;
        case 'n':
            return Piece::B_KNIGHT;
        case 'b':
            return Piece::B_BISHOP;
        case 'r':
            return Piece::B_ROOK;
        case 'q':
            return Piece::B_QUEEN;
        case 'k':
            return Piece::B_KING;

        default:
            return Piece::NONE;
    }
}

// Helper function to map a Piece enum back to a char
static char pieceToChar(Piece p) {
    switch (p) {
        case Piece::W_PAWN:
            return 'P';
        case Piece::W_KNIGHT:
            return 'N';
        case Piece::W_BISHOP:
            return 'B';
        case Piece::W_ROOK:
            return 'R';
        case Piece::W_QUEEN:
            return 'Q';
        case Piece::W_KING:
            return 'K';

        case Piece::B_PAWN:
            return 'p';
        case Piece::B_KNIGHT:
            return 'n';
        case Piece::B_BISHOP:
            return 'b';
        case Piece::B_ROOK:
            return 'r';
        case Piece::B_QUEEN:
            return 'q';
        case Piece::B_KING:
            return 'k';

        default:
            return ' ';
    }
}

void Board::setStartingPosition() { setFen(STARTING_FEN); }

bool Board::setFen(const std::string& fen) {
    clear();

    std::istringstream ss(fen);
    std::string placement, side, castling, ep, halfmove, fullmove;

    if (!(ss >> placement >> side >> castling >> ep)) {
        return false;  // Invalid FEN format
    }

    // 1. Piece Placement
    int rank = 7;  // Start at rank 8 (top row)
    int file = 0;  // Start at file A

    for (char c : placement) {
        if (c == '/') {
            rank--;
            file = 0;
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            file += (c - '0');  // Skip empty squares
        } else {
            Piece p = charToPiece(c);
            if (p != Piece::NONE && rank >= 0 && rank < 8 && file >= 0 && file < 8) {
                putPiece(p, makeSquare(file, rank));
                file++;
            }
        }
    }

    // 2. Active Color
    sideToMove_ = (side == "w") ? Colour::WHITE : Colour::BLACK;

    // 3. Castling Rights
    castling_ = CastlingRights::NONE;
    if (castling.find('K') != std::string::npos) castling_ |= CastlingRights::WHITE_OO;
    if (castling.find('Q') != std::string::npos) castling_ |= CastlingRights::WHITE_OOO;
    if (castling.find('k') != std::string::npos) castling_ |= CastlingRights::BLACK_OO;
    if (castling.find('q') != std::string::npos) castling_ |= CastlingRights::BLACK_OOO;

    // 4. En Passant Square
    if (ep != "-" && ep.length() == 2) {
        int epFile = ep[0] - 'a';
        int epRank = ep[1] - '1';
        if (epFile >= 0 && epFile < 8 && epRank >= 0 && epRank < 8) {
            epSquare_ = makeSquare(epFile, epRank);
        }
    }

    // 5. Halfmove Clock & Fullmove Number (optional defaults if omitted)
    halfmoveClock_ = (ss >> halfmove) ? std::stoi(halfmove) : 0;
    fullmoveNumber_ = (ss >> fullmove) ? std::stoi(fullmove) : 1;

    return true;
}

std::string Board::toFen() const {
    std::string fen;

    // 1. Piece Placement
    for (int rank = 7; rank >= 0; rank--) {
        int emptyCount = 0;
        for (int file = 0; file < 8; file++) {
            Square s = makeSquare(file, rank);
            Piece p = pieceAt(s);

            if (p == Piece::NONE) {
                emptyCount++;
            } else {
                if (emptyCount > 0) {
                    fen += std::to_string(emptyCount);
                    emptyCount = 0;
                }
                fen += pieceToChar(p);
            }
        }
        if (emptyCount > 0) {
            fen += std::to_string(emptyCount);
        }
        if (rank > 0) {
            fen += '/';
        }
    }

    // 2. Active Color
    fen += (sideToMove_ == Colour::WHITE) ? " w " : " b ";

    // 3. Castling Rights
    std::string castlingStr;
    if ((castling_ & CastlingRights::WHITE_OO) != CastlingRights::NONE) castlingStr += 'K';
    if ((castling_ & CastlingRights::WHITE_OOO) != CastlingRights::NONE) castlingStr += 'Q';
    if ((castling_ & CastlingRights::BLACK_OO) != CastlingRights::NONE) castlingStr += 'k';
    if ((castling_ & CastlingRights::BLACK_OOO) != CastlingRights::NONE) castlingStr += 'q';
    fen += castlingStr.empty() ? "-" : castlingStr;

    // 4. En Passant Square
    fen += ' ';
    if (epSquare_ == Square::SQ_NONE) {
        fen += '-';
    } else {
        fen += static_cast<char>('a' + fileOf(epSquare_));
        fen += static_cast<char>('1' + rankOf(epSquare_));
    }

    // 5. Halfmove Clock & Fullmove Number
    fen += ' ' + std::to_string(halfmoveClock_);
    fen += ' ' + std::to_string(fullmoveNumber_);

    return fen;
}
